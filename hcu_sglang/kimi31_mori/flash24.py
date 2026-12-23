"""C8-length FP8 sparse verify. The deployed cabeeed wheel accepts H32/H64; its H24 call is unsupported.
Do not mutate the scheduler of the old H64 graph or change the H48-row path.
"""

import logging
import os
import torch

from hcu_sglang.kimi31_mori._native import is_warming, trace_used

_LOG = logging.getLogger(__name__)
schedulers = {}


def clear():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    schedulers.clear()


def _override_env_present() -> bool:
    return any(
        k in os.environ
        for k in ("FLASH_MLA_FP8_FIXED_SPLITS", "FLASH_MLA_FP8_KERNEL", "FLASH_MLA_FP8_SPLIT_POLICY")
    )


def around_flash_mla_with_kvcache(original, self, **kw):
    if (
        os.environ.get("K31_MORI_PLUGIN") != "1"
        or os.environ.get("HCU_KIMI31_FLASH24", "1") == "0"
        or _override_env_present()
    ):
        return original(self, **kw)
    q = kw.get("q")
    idx = kw.get("indices")
    k = kw.get("k_cache")
    if (
        q is not None and k is not None
        and q.shape == (12, 1, 64, 576) and q.dtype == torch.bfloat16 and q.is_cuda and self.num_q_heads == 24
        and kw.get("kv_format") == "V32" and kw.get("is_fp8_kvcache") and kw.get("head_dim_v") == 512
        and k.shape[1:] == (64, 1, 656) and k.element_size() == 1 and idx is not None and idx.shape == (12, 1, 2048)
        and idx.dtype == torch.int32 and idx.is_contiguous() and kw.get("topk_length") is None
        and kw.get("attn_sink") is None and kw.get("extra_k_cache") is None
        and (is_warming() or torch.cuda.is_current_stream_capturing())
        and not torch.are_deterministic_algorithms_enabled()
    ):
        from sglang.srt.runtime_context import get_parallel, get_exec
        p = get_parallel()
        if (p.attn_tp_size, p.attn_dp_size, p.attn_dcp_size, p.attn_cp_size) == (4, 4, 1, 1) and not get_exec().deterministic.enable_deterministic_inference:
            # Q head padding in SGLang sets heads 24:64 to zero.
            # Keep the row stride and return the first 24 consumed heads.
            head = q[:, :, :32, :]
            key = (id(self), id(kw["tile_scheduler_metadata"]), tuple(k.shape), tuple(head.stride()), idx.stride(), q.device.index)
            if key not in schedulers:
                schedulers[key] = self._call_get_mla_metadata()[0]
            kw = dict(kw)
            kw["q"] = head
            kw["tile_scheduler_metadata"] = schedulers[key]
            kw["num_splits"] = None
            trace_used("flash32")
            return original(self, **kw)
    return original(self, **kw)


def check():
    import flash_mla
    from sglang.srt.runtime_context import get_parallel
    assert not schedulers and not torch.cuda.is_current_stream_capturing()
    assert not _override_env_present()
    r = get_parallel().tp_rank
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(47602 + r)
    with torch.inference_mode():
        c = torch.empty((64 * 1024, 656), device=device, dtype=torch.uint8)
        for i in range(0, len(c), 4096):
            v = c[i : i + 4096]
            v[:, :512] = torch.randn((len(v), 512), device=device, dtype=torch.bfloat16, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
            v[:, 512:528] = (torch.rand((len(v), 4), device=device, generator=gen) * 0.125 + 0.0625).view(torch.uint8)
            v[:, 528:] = torch.randn((len(v), 64), dtype=torch.bfloat16, device=device, generator=gen).view(torch.uint8)
        kv = c.view(1024, 64, 1, 656).view(torch.float8_e4m3fn)
        q = torch.zeros((12, 1, 64, 576), device=device, dtype=torch.bfloat16)
        idx = torch.zeros((12, 1, 2048), device=device, dtype=torch.int32)
        t = idx.new_empty((12, 0))
        seq = idx.new_full((12,), 65536)
        meta = {h: flash_mla.get_mla_metadata()[0] for h in (32, 64)}
        for i in range(16):
            q[:, :, :24].normal_(generator=gen)
            if i == 0:
                q.zero_()
            if i == 1:
                q[:, :, :24] *= 8.0
            idx.random_(0, len(c), generator=gen)
            if i == 2:
                idx[:, :, 64:] = -1
            if i == 3:
                idx[::2].fill_(-1)
            if i == 4:
                idx.fill_(213)
            if i == 5:
                idx[:, 0] = torch.arange(2048, dtype=torch.int32, device=device)

            def calc(h):
                x = q[:, :, :h]
                z, l = flash_mla.flash_mla_with_kvcache(
                    x, kv, t, seq, 512, meta[h],
                    is_fp8_kvcache=True, indices=idx, softmax_scale=192**-0.5,
                )
                return z[:, :, :24], l[:, :24]

            for orig, new in zip(calc(64), calc(32)):
                if not torch.equal(orig, new):
                    raise RuntimeError(("Flash32 verification mismatch", i, int((orig != new).sum()), orig.shape, r))
    _LOG.info("K31 Flash32 verified H24 rank=%d cases=16", r)
