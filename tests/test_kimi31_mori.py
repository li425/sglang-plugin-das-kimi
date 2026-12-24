import ast
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SGLANG_PY = ROOT.parent / "sglang" / "python"


class Kimi31MoriContractTests(unittest.TestCase):
    def test_cold_import_does_not_load_torch(self):
        code = (
            "import sys, hcu_sglang.kimi31_mori, hcu_sglang.kimi31_mori._native; "
            "assert 'torch' not in sys.modules; "
            "assert hcu_sglang.kimi31_mori._native.hip3_config_path().is_file()"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_csrc_assets_present_and_clean(self):
        csrc = ROOT / "hcu_sglang" / "jit_overlay" / "csrc" / "kimi31_mori"
        expected = {
            "situ_rows_v2.hip",
            "route4_gate.hip",
            "router8_mapped.hip",
            "vector_router.hip",
            "kda24.hip",
            "kda24_scales.py",
            "snap24_verify24b.hip",
            "select12_compact.hip",
            "adaptive_topk.h",
            "hip3.config",
            "build_mori.sh",
        }
        present = {p.name for p in csrc.iterdir()}
        self.assertTrue(expected.issubset(present), f"missing: {expected - present}")

    def test_no_experimental_imports_or_hardcoded_paths(self):
        pkg = ROOT / "hcu_sglang" / "kimi31_mori"
        targets = list(pkg.rglob("*.py")) + [
            ROOT / "hcu_sglang" / name
            for name in (
                "kimi31_dsa_pair.py",
                "kimi31_mqa.py",
                "kimi31_kda_snapshot.py",
                "kimi31_index_qk.py",
                "kimi31_decode_lightop.py",
                "kimi31_topk.py",
                "kimi31_day0.py",
            )
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/public/home/", text, str(path))
            self.assertNotIn("hm1223", text, str(path))
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(mod == "opt20" or mod.startswith("opt20."), str(path))
                    self.assertFalse(mod == "d5" or mod.startswith("d5."), str(path))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name == "opt20" or alias.name.startswith("opt20."), str(path))
                        self.assertFalse(alias.name == "d5" or alias.name.startswith("d5."), str(path))

    def test_register_hooks_gated_exclusive_and_idempotent(self):
        from hcu_sglang.kimi31_mori import plugin

        registered = []

        class FakeRegistry:
            @classmethod
            def register(cls, target, hook, hook_type):
                registered.append((target, hook_type))

        class FakeHookType:
            AROUND = "AROUND"
            AFTER = "AFTER"

        fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
        fake_hr.HookRegistry = FakeRegistry
        fake_hr.HookType = FakeHookType
        fake_ckpt = types.ModuleType("hcu_sglang.kimi31_checkpoint")
        fake_ckpt.install_checkpoint_loader = Mock()

        with patch.object(plugin, "_REGISTERED", False), \
             patch.dict(sys.modules, {
                 "sglang.srt.plugins.hook_registry": fake_hr,
                 "hcu_sglang.kimi31_checkpoint": fake_ckpt,
             }):
            with patch.dict(os.environ, {"K31_MORI_PLUGIN": "0"}, clear=False):
                plugin.register_hooks()
                self.assertEqual(registered, [])

            with patch.dict(os.environ, {"K31_MORI_PLUGIN": "1", "HCU_KIMI31_DEEPEP": "1"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "exclusive ownership"):
                    plugin.register_hooks()

            with patch.dict(os.environ, {"K31_MORI_PLUGIN": "1", "HCU_KIMI31_ETP": "1"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "exclusive ownership"):
                    plugin.register_hooks()

            env = {
                "K31_MORI_PLUGIN": "1",
                "HCU_KIMI31_DEEPEP": "0",
                "HCU_KIMI31_ETP": "0",
            }
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("HIPBLASLT_TUNING_OVERRIDE_FILE", None)
                plugin.register_hooks()
                first_count = len(registered)
                self.assertEqual(first_count, 12)
                self.assertTrue(os.environ.get("HIPBLASLT_TUNING_OVERRIDE_FILE", "").endswith("hip3.config"))
                plugin.register_hooks()
                self.assertEqual(len(registered), first_count)
                fake_ckpt.install_checkpoint_loader.assert_called_once()

        sglang_targets = {t: "hcu_sglang/kimi31_mori/plugin.py" for t, _ in registered if t.startswith("sglang.")}
        self.assertEqual(len(sglang_targets), 11)
        if SGLANG_PY.is_dir():
            sys.path.insert(0, str(ROOT / "tools"))
            import scan_hook_targets as scan
            resolvable, unresolvable, undetermined = scan.check_resolvable(sglang_targets, SGLANG_PY, {})
            self.assertEqual(unresolvable, [], f"unresolvable hooks: {unresolvable}")
            self.assertEqual(undetermined, [], f"undetermined hooks: {undetermined}")
            self.assertEqual(sorted(resolvable), sorted(sglang_targets))

    def test_padding_contract(self):
        from hcu_sglang.kimi31_mori import padding
        import torch

        self.assertEqual(padding.target(3, True), 3)
        self.assertEqual(padding.target(6, True), 6)
        self.assertEqual(padding.target(12, True), 12)
        self.assertEqual(padding.target(0, False), 16)
        self.assertEqual(padding.target(5, False), 16)
        with self.assertRaises(ValueError):
            padding.target(5, True)
        with self.assertRaises(ValueError):
            padding.target(17, False)

        x = torch.ones((3, 3584), dtype=torch.bfloat16)
        ids = torch.arange(48, dtype=torch.int32).view(3, 16)
        w = torch.ones((3, 16), dtype=torch.float32)
        gx, gids, gw = padding.shape_inputs(x, ids, w, True)
        self.assertEqual(tuple(gx.shape), (3, 3584))
        ex, eids, ew = padding.shape_inputs(x, ids, w, False)
        self.assertEqual(tuple(ex.shape), (16, 3584))
        self.assertTrue(torch.equal(eids[3:], torch.full((13, 16), -1, dtype=torch.int32)))
        self.assertTrue(torch.equal(ew[3:], torch.zeros((13, 16), dtype=torch.float32)))

    def test_around_hooks_fallback_when_inactive(self):
        from hcu_sglang.kimi31_mori import flash24, link_tp4, router8_mapped, tp4

        orig = Mock(return_value="sentinel")
        with patch.dict(os.environ, {"K31_MORI_PLUGIN": "0"}, clear=False):
            self.assertEqual(tp4.around_reduce_scatter_tensor(orig, None, None, None), "sentinel")
            self.assertEqual(tp4.around_all_gather_into_tensor(orig, None, None, None), "sentinel")
            self.assertEqual(link_tp4.around_gather_shared_expert_inputs(orig, None, None), "sentinel")
            self.assertEqual(flash24.around_flash_mla_with_kvcache(orig, None, q=None), "sentinel")
            self.assertEqual(
                router8_mapped.around_post_process_topk_ids(orig, None, None, None, None, 0),
                "sentinel",
            )


if __name__ == "__main__":
    unittest.main()
