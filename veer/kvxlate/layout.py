"""Byte bases and element strides, independent of a vLLM release or allocator."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import math
import struct

ITEMSIZE = {"bfloat16": 2, "float16": 2, "float8_e4m3fn": 1, "float8_e5m2": 1, "uint8": 1}
FP8_MAX = {"float8_e4m3fn": 448.0, "float8_e5m2": 57344.0}


def _disjoint(a, b):
    """Decide intersection of two bounded affine sets without enumerating a pool."""
    ao, axes_a = a
    bo, axes_b = b
    sa = sum(s * (n - 1) for s, n in axes_a)
    sb = sum(s * (n - 1) for s, n in axes_b)
    if ao > bo + sb or bo > ao + sa:
        return True
    bounds = {}
    for s, n in axes_a + axes_b:
        bounds[s] = bounds.get(s, 0) + n - 1
    terms = sorted(bounds.items(), reverse=True)
    visits = 0

    def hit(i, value):
        nonlocal visits
        visits += 1
        if visits > 10000:
            raise ValueError("cannot prove disjoint planes for these strides")
        if i == len(terms):
            return value == 0
        stride, count = terms[i]
        rest = sum(s * n for s, n in terms[i + 1:])
        lo = max(0, -(-(value - rest) // stride))
        hi = min(count, value // stride)
        return any(hit(i + 1, value - k * stride) for k in range(lo, hi + 1))

    return not hit(0, bo - ao + sb)


@lru_cache(maxsize=128)
def _validate_plane_footprints(planes):
    """Cache a pure proof, never a mutable layout or allocation address."""
    for i, plane in enumerate(planes):
        if any(not _disjoint(plane, prev) for prev in planes[:i]):
            raise ValueError("overlapping layer/K/V planes")


@dataclass
class KVLayout:
    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_size: int
    dtype: str
    allocation_bytes: list
    alloc: list
    base: list
    strides: list
    x: list
    scales: list | None = None
    fp8_format: str | None = None

    @property
    def widths(self):
        return [self.head_size] * 2

    @property
    def num_components(self):
        return 2

    @property
    def format(self):
        return self.fp8_format if self.dtype == "uint8" else self.dtype

    @property
    def itemsize(self):
        return ITEMSIZE[self.dtype]

    def axes(self, layer, kv, *, blocks=True):
        x = self.x[layer][kv]
        sizes = (self.num_blocks, self.block_size, self.num_kv_heads, self.widths[kv] // x, x)
        return [(s, n) for i, (s, n) in enumerate(zip(self.strides[layer][kv], sizes))
                if n > 1 and (blocks or i != 0)]

    def __post_init__(self):
        for n in (self.num_layers, self.num_blocks, self.block_size, self.num_kv_heads, self.head_size):
            if type(n) is not int or n <= 0:
                raise ValueError("geometry must contain positive integers")
        if self.dtype not in ITEMSIZE or (self.dtype == "uint8" and self.fp8_format not in FP8_MAX):
            raise ValueError("unsupported storage dtype or missing uint8 fp8_format")
        if self.dtype != "uint8" and self.fp8_format is not None:
            raise ValueError("fp8_format is only used with uint8 storage")
        if not self.allocation_bytes or any(type(n) is not int or n <= 0 or n % self.itemsize for n in self.allocation_bytes):
            raise ValueError("allocations must contain whole storage elements")
        for table in (self.alloc, self.base, self.strides, self.x):
            if len(table) != self.num_layers or any(len(row) != self.num_components for row in table):
                raise ValueError("plane tables must have shape [num_layers, num_components]")
        planes = [[] for _ in self.allocation_bytes]
        for l, k in product(range(self.num_layers), range(self.num_components)):
            a, base, x, strides = self.alloc[l][k], self.base[l][k], self.x[l][k], self.strides[l][k]
            if type(a) is not int or not 0 <= a < len(planes):
                raise ValueError("invalid allocation index")
            if type(base) is not int or base < 0 or base % self.itemsize:
                raise ValueError("base must be a nonnegative, element-aligned byte offset")
            if type(x) is not int or x <= 0 or self.widths[k] % x:
                raise ValueError("packing factor must divide component width")
            if len(strides) != 5 or any(type(s) is not int or s < 0 for s in strides):
                raise ValueError("expected five nonnegative integer strides")
            axes = self.axes(l, k)
            span = 1
            for s, n in sorted(axes):
                if s < span:
                    raise ValueError("overlapping strides (or unsupported non-nested affine map)")
                span += (n - 1) * s
            if base + span * self.itemsize > self.allocation_bytes[a]:
                raise ValueError("plane lies outside allocation")
            plane = (base // self.itemsize, tuple(axes))
            planes[a].append(plane)
        for allocation in planes:
            _validate_plane_footprints(tuple(allocation))
        if self.scales is not None:
            if self.format not in FP8_MAX or len(self.scales) != self.num_layers or any(len(r) != self.num_components for r in self.scales):
                raise ValueError("scales require fp8 and shape [L, components] or [L, components, H]")
            self.scales = [list(row) for row in self.scales]
            for row in self.scales:
                for k, value in enumerate(row):
                    value = value.tolist() if hasattr(value, "tolist") else value
                    values = value if isinstance(value, (list, tuple)) else [value]
                    if len(values) not in (1, self.num_kv_heads):
                        raise ValueError("scale must be scalar or one value per KV head")
                    values = [struct.unpack("f", struct.pack("f", float(v)))[0] for v in values]
                    if any(not math.isfinite(v) or v <= 0 for v in values):
                        raise ValueError("scales must be finite positive float32")
                    row[k] = values if len(values) > 1 else values[0]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    @classmethod
    def from_views(cls, tensors, logical_dims, *, scales=None, fp8_format=None,
                   allocations=None, axis_order_verified=False):
        """Tensor with L, list of layer tensors, or list of (key, value) tensors."""
        separate = not isinstance(logical_dims, str)
        components = 2
        labels = list(logical_dims) if separate else [logical_dims]
        if separate and len(labels) != 2:
            raise ValueError("separate K/V needs two labels")
        fused = not isinstance(tensors, (list, tuple))
        if fused and separate:
            raise ValueError("separate K/V needs a list of pairs")
        rows = [[tensors]] if fused else ([list(r) for r in tensors] if separate else [[t] for t in tensors])
        if not rows or any(len(r) != len(labels) for r in rows):
            raise ValueError("tensors do not match labels")
        stores, geometry, records, dtype = {}, {}, {}, None
        if allocations is not None:
            allocations = list(allocations)
            if not allocations or any(type(p) is not int or p <= 0 or type(n) is not int or n <= 0
                                      for p, n in allocations):
                raise ValueError("invalid keeper allocation records")
            ranges = sorted((p, p + n) for p, n in allocations)
            if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
                raise ValueError("keeper allocation records overlap")
        for layer, row in enumerate(rows):
            for component, (t, label) in enumerate(zip(row, labels)):
                dims = label.split()
                allowed = {"B", "N", "H", "D", "C", "K", "L", "D/x", "x"}
                if len(dims) != t.ndim or len(set(dims)) != len(dims) or not set(dims) <= allowed:
                    raise ValueError("invalid logical dimension label")
                sizes, strides = dict(zip(dims, t.shape)), dict(zip(dims, t.stride()))
                content = ({"C"} if "C" in dims else {"D/x", "x"} if "x" in dims else {"D"})
                expected = {"B", "N", "H"} | content | ({"L"} if fused else set())
                if not separate and "C" not in dims:
                    expected.add("K")
                if set(dims) != expected or ("K" in sizes and sizes["K"] != 2):
                    raise ValueError("label must describe dense K/V heads, with L only on a fused tensor")
                if "K" in sizes and not axis_order_verified and any(n == 2 for dim, n in sizes.items() if dim != "K"):
                    raise ValueError("ambiguous size-2 axes; verify the backend axis order and set axis_order_verified=True")
                if separate and "C" in dims:
                    raise ValueError("separate component tensors need D or D/x and x, not C")
                d = sizes.get("D", sizes.get("C", 0) // 2 or sizes.get("D/x", 0) * sizes.get("x", 1))
                if "C" in sizes and sizes["C"] != 2 * d:
                    raise ValueError("C must be [K | V] with equal head sizes")
                g = dict(num_layers=sizes.get("L", len(rows)), num_blocks=sizes["B"], block_size=sizes["N"],
                         num_kv_heads=sizes.get("H", 1), head_size=d)
                dt = str(t.dtype).removeprefix("torch.")
                if geometry and (geometry != g or dtype != dt):
                    raise ValueError("inconsistent tensor geometry or dtype")
                geometry, dtype = g, dt
                storage = t.untyped_storage()
                key = (str(t.device), storage.data_ptr())
                if stores and next(iter(stores))[0] != key[0]:
                    raise ValueError("allocations must be on one device")
                a = stores.setdefault(key, (len(stores), storage.nbytes()))[0]
                allocation_offset = 0
                if allocations is not None:
                    matches = [(i, p) for i, (p, n) in enumerate(allocations)
                               if p <= storage.data_ptr() and storage.data_ptr() + storage.nbytes() <= p + n]
                    if len(matches) != 1:
                        raise ValueError("tensor storage must lie within one keeper allocation")
                    a, pointer = matches[0]
                    if pointer % t.element_size():
                        raise ValueError("misaligned keeper allocation base")
                    allocation_offset = storage.data_ptr() - pointer
                x = sizes.get("x", 1)
                sd = strides.get("D", strides.get("C", 0))
                st = [strides["B"], strides["N"], strides.get("H", 0), strides.get("D/x", sd), strides.get("x", 0)]
                for l in range(g["num_layers"]) if fused else [layer]:
                    for k in [component] if separate else range(components):
                        off = t.storage_offset() + l * strides.get("L", 0)
                        if not separate:
                            off += k * strides.get("K", d * strides.get("C", 0))
                        records[l, k] = (a, allocation_offset + off * t.element_size(), st, x)
        tables = [[[records[l, k][i] for k in range(components)] for l in range(geometry["num_layers"])] for i in range(4)]
        return cls(**geometry, dtype=dtype, allocation_bytes=([n for _, n in allocations] if allocations is not None
                                                            else [v[1] for v in stores.values()]),
                   alloc=tables[0], base=tables[1], strides=tables[2], x=tables[3], scales=scales, fp8_format=fp8_format)


def allocation_tensors(tensors):
    """Zero-copy uint8 views of whole storages, in from_views allocation order."""
    import torch

    stores = {}
    def visit(t):
        if isinstance(t, (list, tuple)):
            for child in t:
                visit(child)
        else:
            s = t.untyped_storage()
            key = (str(t.device), s.data_ptr())
            if key not in stores:
                stores[key] = torch.empty(0, dtype=torch.uint8, device=t.device).set_(s, 0, (s.nbytes(),), (1,))
    visit(tensors)
    return list(stores.values())
