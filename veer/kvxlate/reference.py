"""Torch oracle: raw storage gather/scatter and independent float32 conversion."""

import torch

from .layout import FP8_MAX


def _storage(layout, tensor):
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(tensor.untyped_storage(), 0,
                                                                   (tensor.untyped_storage().nbytes(),), (1,))
    return raw.view(torch.int16 if layout.itemsize == 2 else torch.uint8)


def offsets(layout, layer, kv, blocks, device=None):
    b = torch.as_tensor(blocks, dtype=torch.int64, device=device)[:, None, None, None]
    n = torch.arange(layout.block_size, device=device)[None, :, None, None]
    h = torch.arange(layout.num_kv_heads, device=device)[None, None, :, None]
    d = torch.arange(layout.widths[kv], device=device)[None, None, None, :]
    sb, sn, sh, sdhi, sdlo = layout.strides[layer][kv]
    x = layout.x[layer][kv]
    return layout.base[layer][kv] // layout.itemsize + b * sb + n * sn + h * sh + (d // x) * sdhi + (d % x) * sdlo


def logical(layout, bases_as_tensors, blocks):
    """Stored values [L,2,nb,N,H,D]."""
    return torch.stack(logical_components(layout, bases_as_tensors, blocks), dim=1)


def logical_components(layout, bases_as_tensors, blocks):
    """List of stored K and V tensors [L,nb,N,H,D]."""
    planes = []
    for k in range(layout.num_components):
        row = []
        for l in range(layout.num_layers):
            base = _storage(layout, bases_as_tensors[layout.alloc[l][k]])
            row.append(base[offsets(layout, l, k, blocks, base.device)])
        planes.append(torch.stack(row).view(getattr(torch, layout.dtype)))
    return planes


def scatter_logical(layout, bases_as_tensors, blocks, values):
    expected = (layout.num_layers, layout.num_components, len(blocks), layout.block_size, layout.num_kv_heads, layout.head_size)
    if tuple(values.shape) != expected or values.dtype != getattr(torch, layout.dtype):
        raise ValueError("logical values have wrong shape or storage dtype")
    values = values.contiguous().view(torch.int16 if layout.itemsize == 2 else torch.uint8)
    for l in range(layout.num_layers):
        for k in range(layout.num_components):
            base = _storage(layout, bases_as_tensors[layout.alloc[l][k]])
            base[offsets(layout, l, k, blocks, base.device)] = values[l, k]


def _scales(layout, device):
    rows = [[v if isinstance(v, (list, tuple)) else [v] * layout.num_kv_heads for v in row]
            for row in (layout.scales or [[1.0] * layout.num_components for _ in range(layout.num_layers)])]
    return torch.tensor(rows, dtype=torch.float32, device=device)[:, :, None, None, :, None]


def dequantize(layout, values):
    return values.view(getattr(torch, layout.format)).float() * _scales(layout, values.device)


def quantize(layout, values):
    """Float32 -> target storage, clamped and round-to-nearest-even."""
    if layout.format in FP8_MAX:
        values = (values.float() / _scales(layout, values.device)).clamp(-FP8_MAX[layout.format], FP8_MAX[layout.format])
    return values.to(getattr(torch, layout.format)).view(getattr(torch, layout.dtype))
