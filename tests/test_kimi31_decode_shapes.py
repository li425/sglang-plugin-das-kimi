import ast
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang"


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DecodeShapeTests(unittest.TestCase):
    def test_all_balanced_requests(self):
        fusion = load("kimi31_fusions")
        target = {4 * t * ((c + 3) // 4) for c in range(1, 129) for t in (6, 8)}
        self.assertEqual(len(target), 56)
        self.assertEqual({i for i in range(-8, 1057) if fusion._pair_rows(i)}, target)
        tree = ast.parse((ROOT / "kimi31_dense_kernels.py").read_text())
        values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                  and n.targets[0].id in ("_ROUTER_ROWS", "_SHARED_ROWS")}
        for k, count in (("_SHARED_ROWS", 39), ("_ROUTER_ROWS", 20)):
            self.assertEqual(len(set(values[k])), count)
            self.assertTrue(set(values[k]) <= target)
        self.assertIn(192, values["_ROUTER_ROWS"])
        self.assertNotIn(256, values["_ROUTER_ROWS"])

    def test_qualified_graph_widths(self):
        flat = load("kimi31_flat_dp")
        spec = NS(speculative_algorithm="DSPARK")
        par = NS(tp_size=32, attn_dp_size=4, attn_cp_size=1, attn_tp_size=8,
                 moe_ep_size=4, attn_dp_enabled=True, enable_layernorm_sp=False,
                 enable_attn_tp_input_scattered=False, enable_dp_lm_head=True)
        runtime = NS(
            get_parallel=lambda: par, get_spec=lambda: spec,
            get_exec=lambda: NS(comm=NS(boundary_reduction="ar"),
                                overlap=NS(enable_two_batch_overlap=False)),
            get_flags=lambda: NS(capture=NS(enable_torch_compile=False)),
        )
        runner = NS(spec_algorithm=NS(is_dspark=lambda: True),
                    model_config=NS(hf_config=NS(architectures=["KimiK31ForConditionalGeneration"])))
        origin = Mock(return_value=([1, 2, 4, 8, 16, 32], [1, 8]))
        modules = {"torch": NS(version=NS(hip="7")),
                   "sglang.srt.runtime_context": runtime,
                   "sglang.srt.layers.moe.utils": NS(get_moe_a2a_backend=lambda: NS(is_none=lambda: True))}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
            "HCU_KIMI31_FLAT_DP_GATHER": "1", "HCU_KIMI31_FLAT_DP_MIN_BS": "1",
            "SGLANG_RAGGED_VERIFY_MODE": "static",
        }):
            for gamma, width in ((5, 6), (7, 8)):
                spec.speculative_dspark_block_size = gamma
                spec.speculative_num_draft_tokens = width
                self.assertEqual(flat.around_batch_sizes(origin, runner, width), origin.return_value)
                origin.assert_called_with(runner, width, gathered_buffer_required=False)
                with self.assertRaisesRegex(RuntimeError, "capture width"):
                    flat.around_batch_sizes(origin, runner, width - 1)
                spec.speculative_num_draft_tokens = 14 - width
                with self.assertRaisesRegex(RuntimeError, "DSpark 5/6 or 7/8"):
                    flat.around_batch_sizes(origin, runner, 14 - width)
            runner.is_draft_worker = True
            flat.around_batch_sizes(origin, runner, 1, gathered_buffer_required=True)
            origin.assert_called_with(runner, 1, gathered_buffer_required=True)

    def test_partial_aligned_inputs_keep_original_collective(self):
        flat = load("kimi31_flat_dp")
        flat._target_validated = True
        origin = Mock()
        batch = NS(forward_mode=NS(is_target_verify=lambda: True))
        runtime = NS(get_spec=lambda: NS(speculative_num_draft_tokens=8),
                     get_parallel=lambda: NS(attn_tp_size=8))
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime}), \
                patch.dict(os.environ, {"HCU_KIMI31_FLAT_DP_GATHER": "1"}):
            for rows in range(8, 257, 8):
                local = NS(shape=(rows, 7168))
                self.assertIs(flat.around_dp_gather(origin, None, local, batch, True), origin.return_value)
                origin.assert_called_with(None, local, batch, True)
            self.assertEqual(origin.call_count, 32)

    def test_recapture_rollback(self):
        spec = load("kimi31_dspark")
        torch = NS(version=NS(hip="7"), inference_mode=nullcontext,
                   cuda=NS(get_device_properties=lambda i: NS(gcnArchName="gfx938")))
        runtime = NS(get_parallel=lambda: NS(tp_size=32, moe_ep_size=4, attn_dp_size=4, tp_rank=0))
        with patch.dict(sys.modules, {"torch": torch, "sglang.srt.runtime_context": runtime}), \
                patch.dict(os.environ, {"HCU_KIMI31_T6_RECAPTURE": "1"}):
            for gamma in (5, 7):
                backend = type("FullCudaGraphBackend", (), {})()
                worker = type("DSparkWorkerV2", (), {"gamma": gamma})()
                backend._graphs, backend._outputs, backend._capture_inputs = {8: "ok"}, {8: 1}, {8: 2}
                graph = NS(backend=backend, capture_bs=[8], device_module=Mock(),
                           captured_req_width=gamma + 1, capture=Mock())
                runner = NS(decode_cuda_graph_runner=graph, gpu_id=0)
                scheduler = NS(draft_worker=worker, tp_worker=NS(model_runner=runner))
                with self.assertRaisesRegex(RuntimeError, "graph buckets changed"):
                    spec.around_t6_startup(Mock(), scheduler)
                self.assertEqual((backend._graphs, backend._outputs, backend._capture_inputs),
                                 ({8: "ok"}, {8: 1}, {8: 2}))
                graph.capture.side_effect = lambda: backend._graphs.update({8: "new"})
                self.assertEqual(spec.around_t6_startup(lambda s: 7, scheduler), 7)
                self.assertEqual(backend._graphs, {8: "new"})
                graph.captured_req_width = gamma
                spec.around_t6_startup(Mock(), scheduler)
                self.assertEqual(graph.capture.call_count, 2)
