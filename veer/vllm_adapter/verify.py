"""One fused bit comparison per prepared slice, with no per-block Python gathers."""
import torch
import triton
import triton.language as tl
from veer.kvxlate.kernel import _decode, _encode, _load_warmed_kernel, _slab_pointer


@triton.jit(do_not_specialize=["count", "SI", "DI"], do_not_specialize_on_alignment=["SI", "DI"])
def _verify_slabs(SB, DB, SM, DM, SI, DI, Layers, SS, DS, Error, count: tl.int64,
                  SN: tl.constexpr, H: tl.constexpr,
                  WIDTHS: tl.constexpr, SST: tl.constexpr, DST: tl.constexpr,
                  SU: tl.constexpr, DU: tl.constexpr, SV: tl.constexpr, DV: tl.constexpr,
                  SDT: tl.constexpr, DDT: tl.constexpr, RAW: tl.constexpr,
                  RN: tl.constexpr, RH: tl.constexpr, BLOCK_MAJOR: tl.constexpr):
    """Compare every storage unit written by the slab launch."""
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
        expected = tl.load(sp, mask, 0)
        if not RAW:
            ss = tl.load(SS + plane * H + head, head < H, 1)
            ds = tl.load(DS + plane * H + head, head < H, 1)
            expected = _encode(tl.div_rn(_decode(expected, SDT) * ss[:, None, None, None], ds[:, None, None, None]), DDT)
        bad = mask & (tl.load(dp, mask, 0) != expected)
        tl.atomic_or(Error, tl.max(bad.to(tl.int32)))


class Verifier:
    def __init__(self, prepared):
        self.full = prepared._full
        self.error = torch.zeros((), dtype=torch.int32, device=self.full._args[0].device)

    def args(self, wave):
        return (*wave._args[:-1], self.error, wave._args[-1])

    def warmup(self):
        if all(self.full._grid):
            _load_warmed_kernel(_verify_slabs.warmup(*self.args(self.full), **dict(self.full._options), grid=self.full._grid))

    def run(self, wave):
        if all(wave._grid):
            self.error.zero_()
            _verify_slabs[wave._grid](*self.args(wave), **dict(wave._options))
            assert self.error.item() == 0, "translated KV differs"
