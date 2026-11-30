"""Model loader "veer" (attach role): bind every model tensor by name to read-only keeper memory.

The fresh engine published a weight table (name -> keeper allocation id, offset, shape, stride, dtype, kind)
of tensors that already went through vLLM's post-processing, so nothing is loaded or processed here: the
model is built on the meta device and each tensor is replaced by a view of the mapped keeper memory. Any
mismatch in names, shapes, strides or dtypes, or a tensor left on the meta device, fails loudly.
"""

import torch
from torch import nn
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import initialize_model

from veer.client import Keeper, Mapping, tensor_at
from veer.driver import phase
from veer import vllm_adapter
from veer.vllm_adapter import kv


def view(m: Mapping, e: dict) -> torch.Tensor:
    dtype = getattr(torch, e["dtype"])
    itemsize = torch.empty((), dtype=dtype).element_size()
    span = (1 + sum((s - 1) * st for s, st in zip(e["shape"], e["stride"]) if s > 0)) * itemsize
    base = tensor_at(m.va + e["offset"], max(span, itemsize)).view(dtype)
    return base.as_strided(e["shape"], e["stride"])


def _holders(model: nn.Module):
    """Plain objects a module keeps as attributes (a MoE router, say), with their tensor attributes."""
    for mod_name, module in model.named_modules(remove_duplicate=False):
        for attr, obj in vars(module).items():
            if not isinstance(obj, (nn.Module, torch.Tensor)) and hasattr(obj, "__dict__"):
                for key, value in vars(obj).items():
                    if isinstance(value, torch.Tensor):
                        yield f"{mod_name}.{attr}.{key}", obj, key, value


def _repoint(model: nn.Module, replaced: dict) -> int:
    """Point references taken at construction (DeepSeek V4's MoE router keeps the gate's correction bias and hash
    table) at the bound keeper tensors that replaced them; otherwise they stay on the meta device."""
    n = 0
    for _, obj, key, value in list(_holders(model)):
        if id(value) in replaced:
            setattr(obj, key, replaced[id(value)][1])
            n += 1
    return n


def _stale(model: nn.Module) -> list[str]:
    return [name for name, _, _, value in _holders(model) if value.device.type == "meta"]


@register_model_loader("veer")
class VeerLoader(BaseModelLoader):
    def download_model(self, model_config) -> None:
        pass

    def load_weights(self, model: nn.Module, model_config) -> None:
        raise NotImplementedError("the veer loader binds keeper memory in load_model")

    def load_model(self, vllm_config, model_config, prefix: str = "") -> nn.Module:
        keeper = Keeper(torch.cuda.current_device())
        table = keeper.call("get", key="weight_table")["value"]
        with vllm_adapter.shim.set_default_torch_dtype(model_config.dtype), vllm_adapter.shim.meta_build(f"cuda:{torch.cuda.current_device()}"):
            model = initialize_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        import vllm
        reasons = vllm_adapter.shim.older_weight_reasons(model, vllm.__version__)
        if reasons:
            phase("weight_image_refused", reasons=reasons)
            raise ValueError("; ".join(reasons))
        state = vllm_adapter.shim.weight_state(model)
        if state:
            assert state == keeper.call("get", key="weight_state")["value"], "FP8 weight kernel/format changed"
        import vllm
        kv.scale_context(model, keeper.call("get", key="weight_image_version")["value"], vllm.__version__)
        table = kv.adapt_weight_table(model, table)
        quantized = model_config.quantization is not None
        bad = kv.weight_mismatches(model, table, missing_ok=quantized)
        if bad and quantized:  # post-processing may change dtypes (shim.post_process_on_meta): judge, and bind, after it
            phase("weights_checked_after_post_processing", before=len(bad), example=bad[0])
            bad = kv.weight_mismatches(vllm_adapter.shim.post_process_on_meta(model, model_config), table, missing_ok=True)
        assert not bad, f"weights differ from the keeper's weight table ({len(bad)}): {bad[:10]}"

        maps: dict[int, Mapping] = {}
        modules = dict(model.named_modules(remove_duplicate=False))
        replaced: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # id(construction-time tensor) -> (it, bound)
        private: dict[tuple[int, int], torch.Tensor] = {}  # runtime buffers (shim.RUNTIME_BUFFERS) by keeper location
        for name, e in table.items():
            if "cpu" in e:  # small CPU tensors travel by value
                t = torch.tensor(e["cpu"], dtype=getattr(torch, e["dtype"])).reshape(e["shape"])
            elif name.rpartition(".")[2] in vllm_adapter.shim.RUNTIME_BUFFERS:  # scratch, not weights: never shared
                t = private.setdefault((e["id"], e["offset"]), torch.zeros(e["shape"], dtype=getattr(torch, e["dtype"]),
                                                                           device="cuda"))
            else:
                if e["id"] not in maps:
                    maps[e["id"]] = Mapping.reserve(e["size"], torch.cuda.current_device(), read_only=True)
                    maps[e["id"]].map_keeper(keeper, e["id"])
                t = view(maps[e["id"]], e)
            mod_name, _, leaf = name.rpartition(".")
            module = modules[mod_name]
            kind = kv.bind_kind(module, leaf, e)
            if hasattr(module, "attn_backend") and leaf in ("_k_scale", "_v_scale", "_q_scale", "_prob_scale"):
                t = t.clone()
            old = [module._parameters.pop(leaf, None), module._buffers.pop(leaf, None), module.__dict__.get(leaf)]
            if kind == "param":
                module.register_parameter(leaf, nn.Parameter(t, requires_grad=False))
            elif kind == "buffer":
                module.register_buffer(leaf, t)
            else:
                setattr(module, leaf, t)
            for o in old:
                if isinstance(o, torch.Tensor):
                    replaced[id(o)] = (o, getattr(module, leaf))
        repointed = _repoint(model, replaced)
        # Attention layers' `kv_cache` placeholders (`torch.tensor([])` until KV init binds the cache) are not weights
        # and stayed on the meta device; a normal build has them empty on the GPU. On meta, an op that registers a fake
        # implementation runs that instead during the profile run (DeepSeek V4's sparse indexer then never reserved its
        # workspace and failed once locked, measured), so give them the placeholder a normal build has.
        for module in model.modules():
            kv_cache = vars(module).get("kv_cache")
            if isinstance(kv_cache, torch.Tensor) and kv_cache.device.type == "meta":
                module.kv_cache = torch.empty(kv_cache.shape, dtype=kv_cache.dtype, device="cuda")
        device = torch.device("cuda", torch.cuda.current_device())
        added = kv.materialize_scales(model, table, device, vllm_adapter.shim.attention_defaults())
        if added:
            phase("weight_image_adapted", added=added)
        vllm_adapter.shim.rebuild_layer_state(model, model_config, device)
        left = list(kv.model_tensors(model, "meta")) + _stale(model)
        assert not left, f"tensors not in the keeper's weight table stayed on the meta device: {left[:10]}"
        if repointed or private:
            phase("weights_repointed", references=repointed, private_runtime_buffers=len(private),
                  private_bytes=sum(t.nbytes for t in private.values()))
        model._veer_mappings = maps  # keep the read-only mappings alive with the model
        phase("weights_bound", tensors=len(table), allocations=len(maps))
        return model.eval()
