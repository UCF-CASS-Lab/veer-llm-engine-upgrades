"""One fused launch for all pairs, layers and K/V; raw copy or dtype conversion with explicit scales."""

from contextlib import nullcontext
from dataclasses import dataclass
import os

import torch
import triton
import triton.language as tl

from .layout import FP8_MAX

DT = {"bfloat16": 0, "float16": 1, "float8_e4m3fn": 2, "float8_e5m2": 3}
TILE = 4096


def _load_warmed_kernel(kernel):
    if kernel is not None:
        kernel._init_handles()
    return kernel


@triton.jit(do_not_specialize=["N"])
def _zero_byte_ranges(Ranges, Ends, N, TILE: tl.constexpr):
    tile = tl.program_id(0)
    lo, hi = 0, N
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(Ends + mid)
        lo = tl.where(end <= tile, mid + 1, lo)
        hi = tl.where(end > tile, mid, hi)
    prev = tl.load(Ends + lo - 1, mask=lo > 0, other=0)
    base = tl.load(Ranges + lo * 2)
    size = tl.load(Ranges + lo * 2 + 1)
    offset = (tile - prev).to(tl.int64) * TILE + tl.arange(0, TILE)
    tl.store(base.to(tl.pointer_type(tl.uint8)) + offset, 0, offset < size)


def zero_byte_ranges(ranges, device, *, warmup=False):
    """One launch for all spans, or compile the identical keys without accessing KV."""
    if not ranges:
        return
    ends, tiles = [], 0
    for _, size in ranges:
        tiles += triton.cdiv(size, TILE)
        ends.append(tiles)
    spans = torch.tensor(ranges, dtype=torch.int64, device=device)
    prefix = torch.tensor(ends, dtype=torch.int64, device=device)
    if warmup:
        return _load_warmed_kernel(_zero_byte_ranges.warmup(spans, prefix, len(ranges), TILE=TILE, grid=(tiles,)))
    _zero_byte_ranges[(tiles,)](spans, prefix, len(ranges), TILE=TILE)


@triton.jit
def _slab_pointer(Bases, Meta, plane, block, token, head, dim,
                  NS: tl.constexpr, HS: tl.constexpr, UNIT: tl.constexpr, VEC: tl.constexpr):
    m = Meta + plane * 8
    address = tl.load(Bases + tl.load(m)) + tl.load(m + 1)
    offset = block * tl.load(m + 2)
    local = token.to(tl.int32) * NS + head * HS
    if UNIT == 8:
        pointer = address.to(tl.pointer_type(tl.uint64))
    elif UNIT == 4:
        pointer = address.to(tl.pointer_type(tl.uint32))
    elif UNIT == 2:
        pointer = address.to(tl.pointer_type(tl.uint16))
    else:
        pointer = address.to(tl.pointer_type(tl.uint8))
    ALIGN: tl.constexpr = VEC * UNIT
    return tl.multiple_of(pointer + offset + local, (ALIGN, ALIGN, ALIGN, ALIGN)) + dim


@triton.jit
def _decode(raw, DT: tl.constexpr):
    if DT == 0:
        return (raw.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    elif DT == 1:
        return raw.to(tl.float16, bitcast=True).to(tl.float32)
    else:
        M: tl.constexpr = 3 if DT == 2 else 2
        BIAS: tl.constexpr = 7 if DT == 2 else 15
        raw = raw.to(tl.uint32)
        exponent, mantissa = (raw & 0x7f) >> M, raw & ((1 << M) - 1)
        normal = ((exponent + 127 - BIAS) << 23) | (mantissa << (23 - M))
        subnormal = (mantissa.to(tl.float32) * (2.0 ** (1 - BIAS - M))).to(tl.uint32, bitcast=True)
        bits = tl.where(exponent == 0, subnormal, normal)
        if DT == 2:
            bits = tl.where((raw & 0x7f) == 0x7f, 0x7fc00000, bits)
        else:
            bits = tl.where(exponent == 31, tl.where(mantissa == 0, 0x7f800000, 0x7fc00000), bits)
        return (bits | ((raw & 0x80) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _encode(value, DT: tl.constexpr):
    if DT == 0:
        bits = value.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return tl.where((bits & 0x7fffffff) > 0x7f800000, (bits >> 16) | 0x40, rounded).to(tl.uint16)
    elif DT == 1:
        return value.to(tl.float16, fp_downcast_rounding="rtne").to(tl.uint16, bitcast=True)
    else:
        M: tl.constexpr = 3 if DT == 2 else 2
        BIAS: tl.constexpr = 7 if DT == 2 else 15
        MAX: tl.constexpr = 448.0 if DT == 2 else 57344.0
        nan = value != value
        value = tl.minimum(tl.maximum(value, -MAX), MAX)
        bits = value.to(tl.uint32, bitcast=True)
        mag = bits & 0x7fffffff
        rounded = mag + ((1 << (22 - M)) - 1) + ((mag >> (23 - M)) & 1)
        normal = (rounded >> (23 - M)) - ((127 - BIAS) << M)
        scaled = tl.abs(value) * (2.0 ** (BIAS - 1 + M))
        whole = scaled.to(tl.uint32)
        fraction = scaled - whole.to(tl.float32)
        subnormal = whole + ((fraction > 0.5) | ((fraction == 0.5) & ((whole & 1) != 0))).to(tl.uint32)
        code = tl.where(mag < ((128 - BIAS) << 23), subnormal, normal)
        return tl.where(nan, 0x7f, ((bits >> 24) & 0x80) | code).to(tl.uint8)


@triton.jit(do_not_specialize=["count", "SI", "DI"], do_not_specialize_on_alignment=["SI", "DI"])
def _translate_slabs(SB, DB, SM, DM, SI, DI, Layers, SS, DS, count: tl.int64,
                     SN: tl.constexpr, H: tl.constexpr,
                     WIDTHS: tl.constexpr, SST: tl.constexpr, DST: tl.constexpr,
                     SU: tl.constexpr, DU: tl.constexpr, SV: tl.constexpr, DV: tl.constexpr,
                     SDT: tl.constexpr, DDT: tl.constexpr, RAW: tl.constexpr,
                     RN: tl.constexpr, RH: tl.constexpr, BLOCK_MAJOR: tl.constexpr):
    tile, li = tl.program_id(0), tl.program_id(1)
    if BLOCK_MAJOR:
        linear = tile.to(tl.int64) + li.to(tl.int64) * tl.num_programs(0)
        tile, li = linear // tl.num_programs(1), linear % tl.num_programs(1)
    layer = tl.load(Layers + li)
    head = tl.program_id(2) * RH + tl.arange(0, RH)
    row = tl.arange(0, RN)
    pair = tile // tl.cdiv(SN, RN)
    sn = (tile % tl.cdiv(SN, RN)).to(tl.int32) * RN + row
    valid = (pair < count) & (sn < SN)
    sb = tl.load(SI + pair)
    db = tl.load(DI + pair)
    WORD: tl.constexpr = 16 // SU if RAW else 1
    for k in tl.static_range(len(WIDTHS)):
        W = WIDTHS[k]
        dim = (tl.arange(0, triton.next_power_of_2((WIDTHS[k] + WORD - 1) // WORD))[:, None] * WORD
               + tl.arange(0, WORD)[None, :])
        mask = (head[:, None, None, None] < H) & valid[None, :, None, None] & (dim[None, None, :, :] < W)
        plane = layer * len(WIDTHS) + k
        sp = _slab_pointer(SB, SM, plane, sb, sn[None, :, None, None],
                           head[:, None, None, None], dim[None, None, :, :], SST[k][0], SST[k][1], SU, SV[k])
        dp = _slab_pointer(DB, DM, plane, db, sn[None, :, None, None],
                           head[:, None, None, None], dim[None, None, :, :], DST[k][0], DST[k][1], DU, DV[k])
        raw = tl.load(sp, mask, 0)
        if RAW:
            tl.store(dp, raw, mask)
        else:
            ss = tl.load(SS + plane * H + head, head < H, 1)
            ds = tl.load(DS + plane * H + head, head < H, 1)
            value = tl.div_rn(_decode(raw, SDT) * ss[:, None, None, None], ds[:, None, None, None])
            tl.store(dp, _encode(value, DDT), mask)


def _slab_options(src, dst, sr, dr, raw):
    """Uniform affine, D-contiguous planes only; anything else is refused."""
    for layout in (src, dst):
        for k in range(layout.num_components):
            st = layout.strides[0][k]
            if any(layout.x[l][k] != 1 or layout.strides[l][k] != st for l in range(layout.num_layers)) or st[3] != 1:
                raise ValueError("KV layout is not a uniform D-contiguous affine layout")
            if (layout.block_size - 1) * st[1] + (layout.num_kv_heads - 1) * st[2] >= 2**31:
                raise ValueError("KV block exceeds 32-bit element offsets")
    unit = src.itemsize
    widths = tuple(src.widths)
    rh = min(triton.next_power_of_2(src.num_kv_heads), 4)
    rn = min(16, max(1, 4096 // (rh * triton.next_power_of_2(max(widths)))))
    rn = max(2, min(rn, triton.next_power_of_2(src.block_size)))
    def strides_vectors(layout, addresses, size):
        strides, vectors = [], []
        for k in range(layout.num_components):
            b, n, h, _, _ = layout.strides[0][k]
            strides.append((n, h))
            divisors = [b, n, h, *(p // size for p, _ in addresses), *(row[k] // size for row in layout.base)]
            vector = 1
            while vector < 16 // size and all(v % (vector * 2) == 0 for v in divisors):
                vector *= 2
            vectors.append(vector)
        return tuple(strides), tuple(vectors)
    du = dst.itemsize
    sst, sv = strides_vectors(src, sr, unit)
    dstst, dv = strides_vectors(dst, dr, du)
    block_major = any(layout.num_layers > 1 and layout.alloc[0][0] == layout.alloc[1][0]
                      and 0 < abs(layout.base[1][0] - layout.base[0][0]) < layout.strides[0][0][0] * layout.itemsize
                      for layout in (src, dst))
    return dict(SN=src.block_size, H=src.num_kv_heads,
                WIDTHS=widths, SST=sst, DST=dstst, SU=unit, DU=du, SV=sv, DV=dv,
                SDT=DT[src.format], DDT=DT[dst.format], RAW=raw, RN=rn, RH=rh, BLOCK_MAJOR=block_major)


def _slab_metadata(layout, device):
    return torch.tensor([[layout.alloc[l][k], layout.base[l][k], *layout.strides[l][k], 1]
                         for l in range(layout.num_layers) for k in range(layout.num_components)],
                        dtype=torch.int64, device=device)


def _slab_grid(count, layers, options):
    tiles = count * triton.cdiv(options['SN'], options['RN'])
    return tiles, layers, triton.cdiv(options['H'], options['RH'])


def _ids(values, limit, name, device, unique=False):
    if isinstance(values, torch.Tensor):
        if values.dtype != torch.int64 or values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional int64 tensor")
        host = values.cpu().tolist()
    else:
        host = list(values)
    if any(type(v) is not int or not 0 <= v < limit for v in host):
        raise ValueError(f"{name} outside layout bounds")
    if unique and len(set(host)) != len(host):
        raise ValueError(f"duplicate {name}")
    return torch.tensor(host, dtype=torch.int64, device=device)


def _bases(layout, bases):
    if not isinstance(bases, torch.Tensor) or bases.dtype != torch.int64 or bases.shape != (len(layout.allocation_bytes),):
        raise ValueError("bases must be an int64 address tensor, one address per allocation")
    addresses = bases.cpu().tolist()
    if any(p <= 0 or p % layout.itemsize for p in addresses):
        raise ValueError("invalid or misaligned allocation address")
    ranges = sorted((p, p + n) for p, n in zip(addresses, layout.allocation_bytes))
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("allocation address ranges overlap")
    return ranges


def _scale_values(layout):
    return [[v if isinstance(v, (tuple, list)) else [v] * layout.num_kv_heads for v in row]
            for row in (layout.scales or [[1.0, 1.0]] * layout.num_layers)]


def _scales(layout, device):
    return torch.tensor(_scale_values(layout), dtype=torch.float32, device=device)


def _context(device, stream):
    if device.type == "cpu" and (os.environ.get("TRITON_INTERPRET") != "1" or stream is not None):
        raise ValueError("CPU execution requires TRITON_INTERPRET=1 and stream=None")
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


@dataclass(frozen=True, eq=False)
class PreparedWave:
    """Owned, validated launch arguments."""
    _args: tuple
    _options: tuple
    _grid: tuple
    _stream: object

    def run(self, *, stream=None):
        with _context(self._args[0].device, self._stream if stream is None else stream):
            if self._grid[0] and self._grid[1]:
                _translate_slabs[self._grid](*self._args, **dict(self._options))

    def warmup(self):
        if self._grid[0] and self._grid[1]:
            with _context(self._args[0].device, self._stream):
                return _load_warmed_kernel(_translate_slabs.warmup(*self._args, **dict(self._options), grid=self._grid))


@dataclass(frozen=True, eq=False)
class PreparedTranslation:
    """Snapshot of layouts, addresses and the entire ordered index selection."""
    _full: PreparedWave

    def prepare_wave(self, start=0, stop=None):
        """Prebuild a contiguous slice of the prepared pairs, including empty waves."""
        args = self._full._args
        stop = args[-1] if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= args[-1]:
            raise ValueError("wave slice outside prepared selection")
        sliced = (*args[:4], args[4][start:stop], args[5][start:stop], *args[6:9], stop - start)
        grid = _slab_grid(stop - start, self._full._grid[1], dict(self._full._options))
        return PreparedWave(sliced, self._full._options, grid, self._full._stream)

    def run(self, *, stream=None):
        self._full.run(stream=stream)

    def warmup(self):
        self._full.warmup()


def warmup(prepared):
    """Compile every specialization used by a PreparedTranslation, without copying KV."""
    prepared.warmup()


def _prepare(src, sb, dst, db, si, di, layers, stream):
    from .layout import KVLayout

    src, dst = KVLayout.from_dict(src.to_dict()), KVLayout.from_dict(dst.to_dict())
    if (src.num_layers, src.num_kv_heads, src.head_size) != (dst.num_layers, dst.num_kv_heads, dst.head_size):
        raise ValueError("source and target logical geometry differs")
    if src.block_size != dst.block_size:
        raise ValueError("KV block size differs")
    raw = src.format == dst.format and _scale_values(src) == _scale_values(dst)
    if not raw and dst.format in FP8_MAX and dst.scales is None:
        raise ValueError("fp8 target requires explicit scales")
    device = sb.device
    with _context(device, stream):
        sr = _bases(src, sb)
        dr = _bases(dst, db)
        if db.device != device:
            raise ValueError("source and destination addresses must be on the same device")
        if any(a < d and c < b for a, b in sr for c, d in dr):
            raise ValueError("translation needs disjoint source and target allocations")
        ls = _ids(range(src.num_layers) if layers is None else layers, src.num_layers, "layers", device, True)
        si = _ids(si, src.num_blocks, "source indices", device)
        di = _ids(di, dst.num_blocks, "destination indices", device, True)
        if len(si) != len(di):
            raise ValueError("source and destination index counts differ")
        sb, db = sb.clone(), db.clone()
        options = _slab_options(src, dst, sr, dr, raw)
        sm, dm = _slab_metadata(src, device), _slab_metadata(dst, device)
        full = PreparedWave((sb, db, sm, dm, si, di, ls, _scales(src, device), _scales(dst, device), len(si)),
                            tuple(options.items()), _slab_grid(len(si), len(ls), options), stream)
        return PreparedTranslation(full)


def prepare_translation(src_layout, src_bases, dst_layout, dst_bases, src_indices, dst_indices, *,
                        layers=None, stream=None):
    """Prepare immutable metadata and all pairs before the pause; then warmup and run."""
    return _prepare(src_layout, src_bases, dst_layout, dst_bases, src_indices, dst_indices, layers, stream)


def translate(src_layout, src_bases, dst_layout, dst_bases, src_blocks, dst_blocks, *, layers=None, stream=None):
    """Translate whole blocks; use prepare_translation for repeated waves."""
    prepare_translation(src_layout, src_bases, dst_layout, dst_bases, src_blocks, dst_blocks,
                        layers=layers, stream=stream).run()
