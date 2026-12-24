"""MORI SingleChunk contract for a decode-only DP4 x TP4 deployment."""

CAP = 16
CAPTURED = (3, 6, 12)


def target(local_rows, graph):
    if not isinstance(local_rows, int) or not 0 <= local_rows <= CAP:
        raise ValueError("MORI peer capacity exceeded")
    if graph and local_rows not in CAPTURED:
        raise ValueError("Unexpected unsynchronized graph bucket")
    return local_rows if graph else CAP


def shape_inputs(x, ids, w, graph):
    n = x.shape[0]
    count = target(n, graph)
    if ids.shape != w.shape or ids.shape != (n, 16) or x.shape != (n, 3584):
        raise ValueError("Invalid dense route inputs")
    if count == n:
        return x.contiguous(), ids.contiguous(), w.contiguous()
    inputs = x.new_zeros((count, 3584))
    indices = ids.new_full((count, 16), -1)
    weights = w.new_zeros((count, 16))
    if n:
        inputs[:n].copy_(x)
        indices[:n].copy_(ids)
        weights[:n].copy_(w)
    return inputs, indices, weights
