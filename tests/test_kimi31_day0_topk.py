import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

spec=importlib.util.spec_from_file_location('day0_topk',Path(__file__).parents[1]/'hcu_sglang/kimi31_topk.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class Day0TopkTests(unittest.TestCase):
    def test_paged_real_upstream_enum_routes_vendor(self):
        fused=Mock(return_value=object())
        backend=SimpleNamespace(is_sgl_kernel=lambda:True)
        pages,score,lengths,cu=object(),object(),object(),object()
        detection=SimpleNamespace(is_hcu=lambda:True)
        with patch.dict(os.environ,{'SGLANG_DSA_FUSE_TOPK':'1'}),patch.dict(sys.modules,{
            'hcu_sglang.utils.detection':detection,
            'lightop':SimpleNamespace(fast_topk_transform_fused=fused,fast_topk_transform_ragged_fused=Mock())}):
            out=M.around_transform(Mock(side_effect=AssertionError('upstream CUDA called')),backend,score,lengths,2048,SimpleNamespace(name='PAGED'),SimpleNamespace(page_table_1=pages),cu_seqlens_q_topk=cu)
        self.assertIs(out,fused.return_value)
        fused.assert_called_once_with(score=score,lengths=lengths,page_table_size_1=pages,cu_seqlens_q=cu,topk=2048,row_starts=None)

    def test_ragged_prefill_passes_offsets_and_row_starts(self):
        backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        detection = SimpleNamespace(is_hcu=lambda: True)
        lightop = Mock()
        scores, lengths, offsets, starts = (object() for _ in range(4))
        original = Mock()
        with patch.dict(os.environ, {"SGLANG_DSA_FUSE_TOPK": "1"}), patch.dict(
            sys.modules, {"hcu_sglang.utils.detection": detection, "lightop": lightop}
        ):
            result = M.around_transform(
                original, backend, scores, lengths, 2048, SimpleNamespace(name="RAGGED"),
                SimpleNamespace(), topk_indices_offset=offsets, row_starts=starts,
            )
        lightop.fast_topk_transform_ragged_fused.assert_called_once_with(
            score=scores, lengths=lengths, topk_indices_offset=offsets, topk=2048,
            row_starts=starts,
        )
        self.assertIs(result, lightop.fast_topk_transform_ragged_fused.return_value)
        original.assert_not_called()

    def test_verify_opts_in_only_if_lightop_exposes_parallel_candidates(self):
        backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        logits = SimpleNamespace(shape=(32, 133248))
        cu = SimpleNamespace(numel=lambda: 33)
        pages = SimpleNamespace(size=lambda dim: 32)
        metadata = SimpleNamespace(page_table_1=pages)

        def parallel_kernel(*, parallel_candidates=False, **kwargs):
            return parallel_candidates

        def legacy_kernel(**kwargs):
            self.assertNotIn("parallel_candidates", kwargs)
            return False

        with patch.dict(os.environ, {
            "SGLANG_DSA_FUSE_TOPK": "1", "HCU_KIMI31_PARALLEL_VERIFY_TOPK": "1",
        }):
            for kernel, expected in ((parallel_kernel, True), (legacy_kernel, False)):
                with patch.dict(sys.modules, {
                    "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
                    "lightop": SimpleNamespace(
                        fast_topk_transform_fused=kernel,
                        fast_topk_transform_ragged_fused=Mock(),
                    ),
                }):
                    out = M.around_transform(
                        Mock(), backend, logits, object(), 2048, SimpleNamespace(name="PAGED"),
                        metadata, cu_seqlens_q_topk=cu,
                    )
                    self.assertIs(out, expected)

    def test_disabled_retains_existing_wrapper_and_new_kwargs(self):
        original=Mock(return_value=object())
        with patch.dict(os.environ,{'SGLANG_DSA_FUSE_TOPK':'0'}),patch.dict(sys.modules,{'hcu_sglang.utils.detection':SimpleNamespace(is_hcu=lambda:True)}):
            out=M.around_transform(original,SimpleNamespace(is_sgl_kernel=lambda:True),'s','l',2048,'method','meta',packed_extend_topk=True)
        self.assertIs(out,original.return_value)
        self.assertTrue(original.call_args.kwargs['packed_extend_topk'])

if __name__=='__main__':unittest.main()

class VerifyGeometryTests(unittest.TestCase):
    def test_paged_t6_and_t8(self):
        def kernel(*, parallel_candidates=False, **kwargs):
            return parallel_candidates

        lightop = SimpleNamespace(fast_topk_transform_fused=kernel, fast_topk_transform_ragged_fused=Mock())
        backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        with patch.dict(os.environ, {"SGLANG_DSA_FUSE_TOPK": "1", "HCU_KIMI31_PARALLEL_VERIFY_TOPK": "1"}), patch.dict(sys.modules, {
            "lightop": lightop, "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
        }):
            for rows, pages, width, expected in (
                (6, 1, 131072, True), (12, 2, 132096, True), (24, 4, 131072, True),
                (6, 6, 131072, True), (8, 1, 131072, True), (24, 3, 131072, True),
                (6, 2, 131072, False), (12, 1, 131072, False), (6, 1, 32768, False),
            ):
                with self.subTest(rows=rows, pages=pages, width=width):
                    result = M.around_transform(
                        Mock(), backend, SimpleNamespace(shape=(rows, width)), None, 2048,
                        SimpleNamespace(name="PAGED"), SimpleNamespace(page_table_1=SimpleNamespace(size=lambda d: pages)),
                        cu_seqlens_q_topk=SimpleNamespace(numel=lambda: pages + 1),
                    )
                    self.assertEqual(result, expected)
