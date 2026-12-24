import torch


def try_project(layer, q, scale, shared):
    m = shared.shape[0]
    method = getattr(layer, "quant_method", None)
    if (getattr(method, "w8a8_strategy", None) != 3 or getattr(layer, "bias", None) is not None
            or type(method).__name__ != "SlimQuantW4A8Int8LinearMethod"
            or m not in (6, 12) or shared.shape != (m, 7168) or not shared.is_cuda
            or not all(t.shape == shape and t.is_contiguous() and t.dtype == dtype
                       and t.device == shared.device and t.data_ptr() % 16 == 0 for t, shape, dtype in (
                           (q, (m, 3584), torch.int8),
                           (layer.weight, (7168, 3584), torch.int8),
                           (scale, (m, 1), torch.float32),
                           (layer.weight_scale, (7168, 1), torch.float32),
                           (shared, (m, 7168), torch.bfloat16)))):
        return None
    try:
        from lightop.moe.kimi31_tail import project
    except ImportError:
        return None
    return project(q, layer.weight, scale, layer.weight_scale, shared)
