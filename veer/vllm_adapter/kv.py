"""Where tensors live in keeper memory: the weight table and the KV descriptor.

Both describe tensors by (pool record index, byte offset inside that allocation, shape, stride, dtype), so
they compare across processes and releases even though virtual addresses differ.
"""

import bisect
import os

import torch


def _va(rec: tuple) -> int:
    """Address of a pool record: fresh `(index, size, id, va)`, attach `(index, size, va[, "private"])`."""
    return rec[3] if len(rec) == 4 and isinstance(rec[3], int) else rec[2]


def locate(records: list, ptr: int) -> tuple[int, int] | None:
    """(record index, byte offset) of device address `ptr` in a pool's records."""
    starts = sorted((_va(r), r[0], r[1]) for r in records)
    i = bisect.bisect_right([s[0] for s in starts], ptr) - 1
    if i >= 0 and ptr < starts[i][0] + starts[i][2]:
        return starts[i][1], ptr - starts[i][0]
    return None


def describe(t: torch.Tensor, records: list) -> dict | None:
    where = locate(records, t.data_ptr())
    if where is None:
        return None
    return {"alloc": where[0], "offset": where[1], "shape": list(t.shape), "stride": list(t.stride()),
            "dtype": str(t.dtype).removeprefix("torch.")}


def model_tensors(model: torch.nn.Module, device_type: str = "cuda") -> dict[str, tuple[torch.Tensor, str]]:
    """Every tensor the model holds on `device_type`, by full name, with its kind ("param", "buffer" or
    "attr" for plain tensor attributes); tied weights appear under each name. Attention layers' `kv_cache`
    attributes are KV, not weights: KV init rebinds them, so they are left out."""
    out = {n: (t, "param") for n, t in model.named_parameters(remove_duplicate=False)}
    out.update({n: (t, "buffer") for n, t in model.named_buffers(remove_duplicate=False)})
    for mname, m in model.named_modules(remove_duplicate=False):
        for k, v in vars(m).items():
            if isinstance(v, torch.Tensor) and k not in ("_parameters", "_buffers"):
                out.setdefault(f"{mname}.{k}" if mname else k, (v, "attr"))
    return {k: v for k, v in out.items() if v[0].device.type == device_type and not k.endswith(".kv_cache")}


def weight_table(model: torch.nn.Module, records: list) -> tuple[dict, list[str]]:
    """name -> location (plus the keeper allocation `id` and its `size`) for tensors in keeper memory, small
    CPU tensors by value, and the names of GPU tensors outside keeper memory. `records` are a fresh pool's
    `(index, size, id, va)`."""
    by_index = {r[0]: r for r in records}
    table, outside = {}, []
    for name, (t, kind) in model_tensors(model).items():
        d = describe(t, records)
        if d is None:
            outside.append(name)
        else:
            table[name] = {**d, "kind": kind, "id": by_index[d["alloc"]][2], "size": by_index[d["alloc"]][1]}
    for name, (t, kind) in model_tensors(model, "cpu").items():  # e.g. attention `_k_scale_cpu`: by value
        assert t.numel() <= 4096, f"large CPU tensor {name} {list(t.shape)} cannot go into the weight table"
        table[name] = {"kind": kind, "cpu": t.flatten().tolist(), "shape": list(t.shape),
                       "dtype": str(t.dtype).removeprefix("torch.")}
    return table, outside


def weight_mismatches(model: torch.nn.Module, table: dict, missing_ok: bool = False) -> list[str]:
    """Why a model built on the meta device cannot bind the keeper's weight table (empty = it can): a
    tensor missing from the table, a different shape or dtype, or a table entry with no module to go to.
    Shared by the attach loader and the preflight check, so both decide the same way. `missing_ok` for
    quantized models: their post-processing consumes construction-time tensors (FP8 attention scales), so
    a missing one is judged after post-processing, as a tensor left on the meta device."""
    out = []
    for name, (t, _) in model_tensors(model, "meta").items():
        e = table.get(name)
        if e is None and scale_adapter(model, name):
            continue
        if e is None:
            if not missing_ok:
                out.append(f"{name}: not in the weight table")
        elif list(t.shape) != e["shape"] or str(t.dtype).removeprefix("torch.") != e["dtype"]:
            out.append(f"{name}: {list(t.shape)} {t.dtype} vs table {e['shape']} {e['dtype']}")
    modules = dict(model.named_modules(remove_duplicate=False))
    out += [f"{n}: no module {n.rpartition('.')[0]!r}" for n in table if n.rpartition(".")[0] not in modules]
    return out


def canonical_semantics(semantics):
    return {**semantics, "backends": sorted({"FLASH_ATTN" if b == "FLASH_ATTN_VLLM_V1" else b
                                             for b in semantics["backends"]})}


def canonical_descriptor(desc):
    return {**desc, "semantics": canonical_semantics(desc["semantics"])}


def kv_semantics(model: torch.nn.Module, cache_config) -> dict:
    """What the KV bytes mean, beyond names and shapes (same shapes, different
    meaning): attention backends and KV dtypes of the attention layers, and the resolved KV layout. Read
    from a real or a meta-built model alike, so the preflight and the engine compare the same fields."""
    attn = [m for m in model.modules() if hasattr(m, "attn_backend") and hasattr(m, "kv_cache_dtype")]
    if hasattr(cache_config, "get_resolved_kv_cache_layout"):  # 0.30+; resolved only inside an engine core
        try:
            layout = str(cache_config.get_resolved_kv_cache_layout())
        except ValueError:
            layout = os.environ.get("VLLM_KV_CACHE_LAYOUT", "unresolved")
    else:  # 0.22-0.29
        from vllm.v1.attention.backends.utils import get_kv_cache_layout

        layout = str(get_kv_cache_layout())
    return canonical_semantics({"backends": sorted({m.attn_backend.get_name() for m in attn}),
            "kv_dtypes": sorted({str(m.kv_cache_dtype) for m in attn}), "layout": layout})


def kv_descriptor(kv_caches: list[torch.Tensor], records: list, block_size: int, num_blocks: int,
                  semantics: dict, logical_dims: str | None = None, version: str | None = None) -> dict:
    semantics = canonical_semantics(semantics)
    layers = [describe(t, records) for t in kv_caches]
    assert all(layers), "a KV cache tensor is outside keeper memory"
    return {"block_size": block_size, "num_blocks": num_blocks, "layers": layers, "semantics": semantics,
            "logical_dims": logical_dims or kv_dims(version, backends=semantics["backends"])}


def kv_pages(forward_context: dict, kv_cache_config, records: list, page_format: str | None) -> dict:
    """Descriptor fields of a KV cache with several groups (veer/kvxlate/grouped.py): the layer names of each group,
    and per layer where its block-0 page sits, the block stride and the page bytes. Read from each layer's own bound
    cache (several groups overlay: their first pages share an address) and its spec's page size."""
    groups = [list(g.layer_names) for g in kv_cache_config.kv_cache_groups]
    pages = {}
    for g in kv_cache_config.kv_cache_groups:
        for n in g.layer_names:
            spec = g.kv_cache_spec.kv_cache_specs[n] if hasattr(g.kv_cache_spec, "kv_cache_specs") else g.kv_cache_spec
            t = forward_context[n].kv_cache
            t = t[0] if isinstance(t, (list, tuple)) else t
            assert t.shape[0] == kv_cache_config.num_blocks, f"{n}: KV view {list(t.shape)} does not lead with its blocks"
            where = locate(records, t.data_ptr())
            assert where is not None, f"{n}: KV page outside keeper memory"
            pages[n] = {"alloc": where[0], "offset": where[1], "block_stride": t.stride(0) * t.element_size(),
                        "page": spec.page_size_bytes}
    return {"groups": groups, "pages": pages, "page_format": page_format}


SCALE_ATTRS = {"_k_scale_cpu", "_v_scale_cpu", "_q_scale", "_prob_scale", "q_range", "k_range", "v_range"}
RANGES = {"q_range", "k_range", "v_range"}
SCALES = {"_k_scale", "_v_scale", "_q_scale", "_prob_scale"}


def bind_kind(module, leaf: str, entry: dict) -> str:
    """How the loader binds a table tensor: an attention scale takes this release's kind; the rest keep the table's."""
    if leaf in SCALES and hasattr(module, "attn_backend") and isinstance(getattr(module, leaf, None), torch.Tensor):
        return "param" if leaf in module._parameters else "buffer" if leaf in module._buffers else "attr"
    return entry["kind"]


SCALE_TRANSITIONS = {(f"0.{a}", f"0.{b}") for a,b in
                     ((25,26),(26,25),(26,27),(27,26),(27,28),(28,27),
                      (28,29),(29,28),(29,30),(30,29),(30,31),(31,30))}


def scale_context(model, source_version, target_version):
    model._veer_scale_transition = tuple(".".join(v.split(".")[:2]) for v in (source_version,target_version))


def known_attention(module):
    import importlib
    cls = type(module)
    path = "vllm.model_executor.layers.attention.attention"
    if cls.__module__ != path or cls.__name__ != "Attention":
        return False
    return cls is getattr(importlib.import_module(path), "Attention")


def _scale_kind(leaf):
    return "buffer" if leaf in ("_q_scale", "_prob_scale") else "attr"


def scale_adapter(model, name: str) -> bool:
    parent, _, leaf = name.rpartition(".")
    module = dict(model.named_modules(remove_duplicate=False)).get(parent)
    if (getattr(model, "_veer_scale_transition", None) not in SCALE_TRANSITIONS or
        leaf not in SCALE_ATTRS or module is None or not known_attention(module)):
        return False
    tensor = getattr(module, leaf, None)
    kind = "param" if leaf in module._parameters else "buffer" if leaf in module._buffers else "attr"
    return (isinstance(tensor, torch.Tensor) and tensor.shape == torch.Size([]) and
            tensor.dtype == torch.float32 and kind == _scale_kind(leaf))


def adapt_weight_table(model, table: dict) -> dict:
    """Drop range attributes the new release removed, only on known attention classes and transitions."""
    modules = dict(model.named_modules(remove_duplicate=False))
    def removed(name,e):
        parent,_,leaf = name.rpartition(".")
        module = modules.get(parent)
        return (getattr(model,"_veer_scale_transition",None) in SCALE_TRANSITIONS and
                module is not None and known_attention(module) and leaf in RANGES and
                not hasattr(module,leaf) and e.get("shape") == [] and e.get("dtype") == "float32" and
                e.get("kind") == "attr")
    return {n:e for n,e in table.items() if not removed(n,e)}


def materialize_scales(model, table: dict, device, defaults) -> list[str]:
    """Use this release's constructor defaults, or the bound GPU scale for a CPU mirror."""
    added = []
    modules = dict(model.named_modules(remove_duplicate=False))
    for name, (t, kind) in model_tensors(model, "meta").items():
        if name in table or not scale_adapter(model, name):
            continue
        parent, _, leaf = name.rpartition(".")
        module = modules[parent]
        if leaf in ("_k_scale_cpu", "_v_scale_cpu"):
            value = getattr(module, leaf.removesuffix("_cpu")).detach().cpu().clone()
        else:
            value = defaults[leaf].to(device=device, dtype=t.dtype).clone()
        assert list(value.shape) == list(t.shape), f"scale default shape: {name}"
        if kind == "buffer":
            module._buffers[leaf] = value
        else:
            setattr(module, leaf, value)
        added.append(name)
    return added


def kv_dims(version: str | None = None, backends=()) -> str:
    """Logical tensor axes, independent of the backend's physical stride order."""
    version = version or _vllm_version()
    minor = int(version.split(".")[1])
    if "TRITON_ATTN" in backends and 11 <= minor <= 22:
        return "B K N H D"
    return "K B N H D" if minor <= 22 else "B K N H D" if minor <= 25 else "B H N C"


def _vllm_version() -> str:
    import vllm
    return vllm.__version__


def translation_layout(desc: dict, records: list):
    """Keeper-relative affine maps; allocation indices are compact and deterministic."""
    from veer.kvxlate import KVLayout, grouped
    if grouped.is_grouped(desc):  # pages of several groups: the envelope (one span per block) plans and accounts
        alloc = {p["alloc"] for p in desc["pages"].values()}
        if len(alloc) != 1:
            raise ValueError(f"grouped KV pages span {len(alloc)} allocations")
        by_index = {r[0]: r for r in records}
        used = [by_index[alloc.pop()]]
        return grouped.envelope(desc, records), used
    dims = desc["logical_dims"].split()
    if dims not in (["K", "B", "N", "H", "D"], ["B", "K", "N", "H", "D"], ["B", "H", "N", "C"]):
        raise ValueError(f"unsupported KV axes {dims}")
    by_index = {r[0]: r for r in records}
    indices = sorted({e["alloc"] for e in desc["layers"]})
    records = [by_index[i] for i in indices]
    alloc, base, strides, geometry = [], [], [], None
    for e in desc["layers"]:
        sizes, st = dict(zip(dims, e["shape"], strict=True)), dict(zip(dims, e["stride"], strict=True))
        d = sizes["C"] // 2 if "C" in sizes else sizes["D"]
        g = (sizes["B"], sizes["N"], sizes["H"], d, e["dtype"])
        if geometry is not None and geometry != g:
            raise ValueError("heterogeneous KV layers")
        if ("C" in sizes and sizes["C"] != 2 * d) or ("K" in sizes and sizes["K"] != 2):
            raise ValueError("KV must have two equal components")
        geometry = g
        item = torch.empty((), dtype=getattr(torch, e["dtype"])).element_size()
        a = indices.index(e["alloc"])
        alloc.append([a, a])
        base.append([e["offset"], e["offset"] + item * (st["K"] if "K" in st else d * st["C"])])
        stride = [st["B"], st["N"], st["H"], st.get("D", st.get("C")), 0]
        strides.append([stride, stride])
    b, n, h, d, dtype = geometry
    if (b, n) != (desc["num_blocks"], desc["block_size"]):
        raise ValueError("descriptor block geometry disagrees with tensor axes")
    return KVLayout(len(alloc), b, n, h, d, dtype, [r[1] for r in records], alloc, base, strides,
                    [[1, 1] for _ in alloc], scales=desc.get("scales"), fp8_format=desc.get("fp8_format")), records


KNOWN_BACKENDS = {"FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "TRITON_ATTN_VLLM_V1", "FLEX_ATTENTION"}


def translation_reasons(old: dict, new: dict, old_records: list, new_records: list) -> list[str]:
    """An empty list permits translation; unsupported meaning changes fail closed."""
    from veer.kvxlate import grouped
    from veer.kvxlate.layout import FP8_MAX
    if grouped.is_grouped(old) or grouped.is_grouped(new):  # several groups of opaque pages: only a pure page move
        return grouped.reasons(old, new, old_records, new_records)
    try:
        old, new = canonical_descriptor(old), canonical_descriptor(new)
        a, _ = translation_layout(old, old_records)
        b, _ = translation_layout(new, new_records)
        for field in ("num_layers", "num_kv_heads", "head_size", "block_size"):
            if getattr(a, field) != getattr(b, field):
                raise ValueError(f"KV {field} differs")
        if b.num_blocks < a.num_blocks:
            raise ValueError(f"KV num_blocks shrinks ({a.num_blocks} vs {b.num_blocks})")
        if b.format in FP8_MAX and not b.scales:
            raise ValueError(f"KV dtype {b.format} target without scales")
        if a.format in FP8_MAX and b.format not in FP8_MAX and any(
                x != 1.0 for row in a.scales or [] for c in row for x in (c if isinstance(c, list) else [c])):
            raise ValueError(f"KV dtype {a.format} source with scales other than 1.0")
        backends = set(old["semantics"]["backends"]) | set(new["semantics"]["backends"])
        if not backends or not backends <= KNOWN_BACKENDS:
            raise ValueError(f"unsupported KV backend {sorted(backends)}")
        return []
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return [str(e)]
