import json
import struct
import sys
from pathlib import Path

import numpy as np


def pack(model, output):
    model = Path(model)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    suffix = "self_attn.f_a_proj.weight"
    keys = sorted(key[:-len(suffix)] for key in index if key.endswith(suffix))
    scales = {}
    for prefix in keys:
        layer = int(prefix.split(".layers.")[1].split(".")[0])
        rows = []
        for projection in "qkv":
            key = prefix + "self_attn." + projection + "_proj.weight_scale"
            path = (model / index[key]).resolve()
            if not path.is_relative_to(model.resolve()):
                raise ValueError("Scale must be in the selected checkpoint")
            with path.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                if size > 100_000_000:
                    raise ValueError("Unexpected safetensors header size")
                desc = json.loads(stream.read(size))[key]
                begin, end = desc["data_offsets"]
                if desc["dtype"] != "F32" or begin < 0 or end - begin != 12288 * 4:
                    raise ValueError("Unexpected KDA scale layout")
                stream.seek(8 + size + begin)
                data = stream.read(12288 * 4)
                if len(data) != 12288 * 4:
                    raise ValueError("Truncated KDA scale vector")
                rows.append(np.frombuffer(data, dtype="<f4").reshape(4, 3072))
        scales[layer] = np.concatenate(rows, axis=1)
    if len(scales) != 69:
        raise ValueError("Expected all 69 KDA layers")
    data = np.zeros((4, max(scales) + 1, 9216), np.float32)
    for layer, rows in scales.items():
        if not np.isfinite(rows).all() or (rows <= 0).any():
            raise ValueError("Invalid KDA scale")
        data[:, layer] = rows
    with Path(output).open("wb") as stream:
        np.save(stream, data, allow_pickle=False)


if __name__ == "__main__":
    pack(sys.argv[1], sys.argv[2])
