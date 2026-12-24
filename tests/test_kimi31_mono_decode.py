import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang"


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / (stem + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MonoDecodeContractTests(unittest.TestCase):
    def test_precomputed_routes_must_share_logits_and_bias(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            front = load("kimi31_mono_front")
        logits, bias, result = object(), object(), object()
        ctx = front._routes()
        self.assertIsNone(front.select(logits, bias, 1, True))
        token = ctx.set((logits, bias, result))
        try:
            self.assertIs(front.select(logits, bias, 1.0, True), result)
            self.assertIs(front.select(logits, bias, 2.0, False), result)
            self.assertIsNone(front.select(object(), bias, 1, False))
            self.assertIsNone(front.select(logits, object(), None, True))
            self.assertIsNone(front.select(logits, bias, 2, True))
        finally:
            ctx.reset(token)
        self.assertIsNone(front.select(logits, bias, 1, False))

    def test_draft_prefill_and_other_widths_preserve_call(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            mod = load("kimi31_draft_kv")
        model = object()
        for width in (None, 5, 7, 8):
            loc = None if width is None else SimpleNamespace(ndim=2, shape=(1, width))
            original = Mock()
            arguments = dict(target_hidden=object(), pool=object(), positions=object(),
                             cache_loc=object(), cache_loc_2d=loc, commit_lens=object())
            result = mod.around_write(original, model, **arguments)
            self.assertIs(result, original.return_value)
            original.assert_called_once_with(model, **arguments)

    def test_draft_projection_once(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            mod = load("kimi31_draft_kv")
        original = Mock()
        with patch.object(mod, "try_write", return_value=True) as write:
            self.assertIsNone(mod.around_write(original, 1, example=2))
            write.assert_called_once_with(1, example=2)
            original.assert_not_called()

    def test_draft_checks_for_replaced_layers(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            mod = load("kimi31_draft_kv")
        self.assertIsNone(mod._plan(SimpleNamespace(), None))

    def test_caller_falls_back_without_native_pair(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            pair = load("kimi31_dsa_pair")
            residual = load("kimi31_residual_pair")
        with patch.dict(os.environ, {"HCU_KIMI31_EP4_NATIVE_DIR": ""}):
            self.assertIsNone(pair.native(6))
            self.assertFalse(residual.available())
            self.assertFalse(pair.scope.get())

    def test_decline_non_slim_and_biased_output(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            mod = load("kimi31_mono_tail")
        for owner in (SimpleNamespace(), SimpleNamespace(bias=object())):
            self.assertIsNone(mod.try_project(owner, None, None, SimpleNamespace(shape=(6, 7168))))
