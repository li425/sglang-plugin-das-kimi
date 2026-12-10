import importlib.util
import os
from pathlib import Path
import unittest

import torch


path = Path(__file__).resolve().parents[2] / "hcu_sglang/kimi31_prefix_mask.py"
spec = importlib.util.spec_from_file_location("kimi31_mask_kernel", path)
kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)


class PrefixMaskTests(unittest.TestCase):
    def test_strides_and_block_edges(self):
        device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        for rows, width in [(0, 513), (8, 0), (8, 511), (8, 512), (8, 513), (8, 1025)]:
            with self.subTest(rows=rows, width=width):
                storage = torch.arange(rows * 2 * width, device=device, dtype=torch.float32)
                storage = storage.reshape(rows, 2 * width)
                reference = storage.clone()
                starts = torch.zeros(2 * rows, device=device, dtype=torch.int32)[::2]
                starts.copy_(torch.tensor(
                    [-1, 0, 1, 511, 512, 513, width, width + 1][:rows], device=device
                ))
                reference[:, ::2].masked_fill_(
                    torch.arange(width, device=device)[None, :] < starts[:, None],
                    -float("inf"),
                )
                kernel.clear_prefix(storage[:, ::2], starts)
                torch.testing.assert_close(storage, reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
