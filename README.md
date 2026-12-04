# Veer

**Upgrade vLLM under live traffic, without dropping a request or reloading the model.**

vLLM releases come often, with faster kernels, bug fixes and support for new models. Adopting one on a serving
instance today means a restart. You either drain it, waiting for long requests to finish while new ones queue, or you
kill it, and every running request starts over and recomputes its whole context. Long agentic sessions and large
models make both worse.

Veer upgrades a running vLLM engine to a new release in place. The new release starts beside the old one on the same
GPUs and adopts the model weights and the KV cache where they already are in GPU memory. Running requests then move to
the new release and continue from their next token. Clients see a short pause instead of a restart.

## Live upgrade demo

Three clients stream tokens from GPT-OSS-120B on one NVIDIA B200 as Veer upgrades vLLM from 0.30.0 to 0.31.0. The longest gap between token deliveries was **2.26 seconds**, and throughput stayed above zero throughout the handoff on the dashboard's five-second window.

[![Animated dashboard showing token throughput and handoff events during the live vLLM upgrade](veer-demo/veer-upgrade.gif)](veer-demo/veer-upgrade.mp4)

[Watch the 66-second MP4](veer-demo/veer-upgrade.mp4) | [Run the demo on HiPerGator](veer-demo/README.md)

## Highlights

- **Running requests keep going.** Each request keeps its KV cache and resumes with one decode step on the new
  release. Every token reaches its client exactly once.
- **No model reload.** A small per-GPU daemon, the *keeper*, owns the GPU memory of the weights and the KV cache. The
  new release maps that memory instead of loading the model again.
- **Stock vLLM.** Each release comes from PyPI, unmodified. Veer plugs in through vLLM's plugin entry point,
  `worker_cls` and a model loader. The few private vLLM internals it needs are isolated in
  [`veer/vllm_adapter/shims/`](veer/vllm_adapter/shims/), one file per release family.
- **Across KV layouts.** When the new release stores KV differently, Veer translates it during the pause. It can also
  convert BF16 KV to FP8 when you ask for it.
- **Safe fallbacks.** A preflight checks what the new release can reuse. Whatever it can't reuse is reloaded or
  recomputed, and the reason is logged. If anything fails before the switch, the old release keeps serving.
- **Tensor and expert parallelism.** One keeper per GPU; each rank adopts its own share.

## How it works

```
              clients
                 |  token-level HTTP API
           +-----v------+
           |   router   |  per-request token state, upgrade orchestration
           +--+------+--+
  old release |      | new release
     +--------v-+  +-v--------+
     | vLLM X   |  | vLLM Y   |  Veer adapter loaded as a vLLM plugin
     +-----+----+  +----+-----+
           |  file descriptors over a Unix socket
     +-----v------------v-----+
     |  keeper (one per GPU)  |  owns weight and KV memory, never imports vLLM
     +------------------------+
```

1. **Prepare.** The new release starts beside the old one. It takes the GPU in short turns, so the old release keeps
   serving while the new one compiles and captures its graphs. It attaches to the keeper's weights and maps the live
   KV.
2. **Switch.** The router holds new arrivals, freezes the old engine between two steps, hands its running requests to
   the new engine and releases them. Only metadata changes hands: no weights are loaded and no KV is recomputed.
3. **Retire.** The old engine detaches from the GPU memory and exits.

[docs/DESIGN.md](docs/DESIGN.md) covers the processes, memory ownership, each step of an upgrade, compatibility rules,
failure handling and limits.

## Supported

| | |
|---|---|
| vLLM | Recorded release environments: 0.28.0, 0.29.0, 0.30.0 and 0.31.0. Earlier shim entries have partial test coverage. Tested upgrade pairs: 0.28.0 -> 0.29.0 and 0.30.0 -> 0.31.0 |
| Models | Tested: Qwen3-30B-A3B-FP8, DeepSeek-V4-Flash (FP8), GPT-OSS-120B (MXFP4, recorded demo) |
| Hardware | NVIDIA GPUs on Linux. Tested: GH200, RTX PRO 4000 Blackwell, B200 (recorded demo) |
| Parallelism | Tensor and expert parallelism on one node |

Veer is a research prototype. It upgrades one engine on one node, and it fixes the size of the KV pool so that the new
release fits beside the old one. See [Limits](docs/DESIGN.md#7-limits).

## Install

You need Linux, Python 3.12, NVIDIA GPUs with a CUDA driver, and [`uv`](https://docs.astral.sh/uv/).

```bash
# Run from the repository root.
uv sync --extra tools                  # .venv: keeper, router, load generator, simulator (no torch, no vLLM)
scripts/setup_env.sh 0.30.0            # .venvs/vllm-0.30.0: that vLLM release from PyPI, plus Veer
scripts/setup_env.sh 0.31.0            # one environment per release you upgrade between
```

Veer uses two kinds of environment. `.venv` runs the keeper, the router and the benchmarks. Each
`.venvs/vllm-<version>` runs one vLLM release with the Veer plugin.

## Quick start

First check that the plugin loads, using a small model:

```bash
scripts/download_assets.sh Qwen3-0.6B
CUDA_VISIBLE_DEVICES=<gpu-uuid> .venvs/vllm-0.31.0/bin/python scripts/smoke.py
```

Then upgrade a loaded engine from 0.30.0 to 0.31.0. `bench.run` starts the keepers, the router and the old release,
sends load, triggers the upgrade and records everything:

```bash
scripts/download_assets.sh Qwen3-30B-A3B-FP8
.venv/bin/python -m bench.run configs/exp/check_moe30tp4.yaml --modes shadow --seeds 0 --gpu <uuid,uuid,uuid,uuid>
```

Select GPUs by UUID (`nvidia-smi -L`) and make sure they are free. `shadow` is Veer's upgrade. For comparison, `drain`
and `restart` are the usual restarts, and `steady` serves with no upgrade. All methods are listed in
[docs/DESIGN.md](docs/DESIGN.md#4-baselines-and-other-modes).

### Your own model

Copy a config from [`configs/exp/`](configs/exp/) and change:

- `model`, `model_id`, `model_revision`: the model directory, its Hugging Face ID and revision.
- `old`, `new`: the vLLM releases to upgrade between. Each needs its `scripts/setup_env.sh` environment.
- `engine_args`: passed to vLLM as is. Keep `enable_prefix_caching: true`. Set `num_gpu_blocks_override` so the new
  release fits beside the old one; [`scripts/size_headroom.py`](scripts/size_headroom.py) sizes it for your GPU.
- `workload` and `timing`: the load to send, and when to trigger the upgrade.

### Reading an upgrade

Each run writes `results/<date>_<name>-<mode>_<seed>/`:

- `router_phases.jsonl` is the upgrade's timeline. It starts with `trigger`, the new release's start-up `turn`s and
  `prepared`. The pause runs from `hold` through `frozen` and `injected` to `released`, and the upgrade ends with
  `old_killed` and `upgrade_done`. A `fallback` or `rollback` phase says what Veer did instead, and why.
- `summary.json` holds the run's metrics, including latency, failed requests and how many requests moved.
- `driver_<n>_<version>_<role>.log` is each engine's vLLM log. Look here first when an engine doesn't start.

### Router API

The router serves clients on `127.0.0.1:<port_base>`. Prompts are token IDs. The reply streams one JSON line per batch
of new tokens, `{"t": [...]}`.

| Endpoint | Body |
|---|---|
| `POST /generate` | `request_id`, `prompt_token_ids`, `max_tokens`; optional `temperature`, `top_p`, `top_k`, `seed`, `ignore_eos` |
| `POST /upgrade` | `mode`, for example `"shadow"`; returns when the upgrade is done |
| `GET /state` | the requests the router holds, and whether an upgrade is running |

## Fleet simulation

The fleet simulator uses recorded single-instance calibrations and request traces on CPU. Its outputs estimate fleet behavior. The [dashboard recording](#live-upgrade-demo) shows measured behavior on one B200.

From the repository root, install the tools environment with `uv sync --extra tools`. For a 16-instance ShareGPT run at 50% load:

```bash
scripts/download_sim_inputs.sh sharegpt
scripts/run_simulator.sh short
```

For all 12 fleets and their service-level objective (SLO) scores:

```bash
scripts/download_sim_inputs.sh
scripts/run_simulator.sh long
```

The long run writes the latency bounds to `out/data/simulator/fleet_slo_bounds_64.json` and the scores to `out/data/simulator/fleet_scores.txt`. For each strategy, the largest passing wave is the largest tested number of instances upgraded together whose SLO attainment stays within two percentage points of the no-upgrade fleet over the same time interval. A result of `none` means every tested wave missed that threshold. Run `scripts/run_simulator.sh score` to score again using the generated bounds and completed runs. The search simulates any missing runs it needs. Set `JOBS` to limit CPU parallelism.

## Development

```bash
.venv/bin/python -m pytest tests/test_gate.py tests/test_switch_policy.py tests/test_sim.py   # CPU only
CUDA_VISIBLE_DEVICES="" .venvs/vllm-0.31.0/bin/python -m pytest tests -m "not gpu" --ignore tests/test_sim.py         # shims, KV translation
scripts/run_tests.sh 0.31.0 keeper -m gpu tests/test_keeper.py                                # on a free GPU
```

Hiding GPUs in the second command enables the Triton interpreter tests. Repeat it in each release environment you want to check. The locked versions are listed in [`envs/`](envs/). The GPU-marked suite can be run separately with `scripts/run_tests.sh 0.31.0 gpu-all -m gpu tests` on an available GPU.

**Supporting a new vLLM release.** Map its version to a shim family in `SHIMS` and `KV_LAYOUT`
([`veer/vllm_adapter/__init__.py`](veer/vllm_adapter/__init__.py)). If the release changed an internal Veer relies on,
add a module under `veer/vllm_adapter/shims/`. Each patch there carries a comment naming its target symbol, why it is
needed and the releases it was verified in. Then run the tests in that release's environment.

### Repository layout

```
veer/              keeper.py, vmm.py, client.py      GPU memory daemon and its client
                   router.py, upgrade.py, driver.py  client gateway, upgrade lifecycle, cross-engine scheduler
                   kvxlate/, xlate_plan.py           KV translation kernels
                   vllm_adapter/                     vLLM plugin: worker, loader, shims/
bench/             run.py, loadgen.py, metrics.py    one run, its load and its metrics
sim/               fleet simulator: upgrading many instances
configs/           experiment configs and workloads
scripts/           environment and model setup, experiment drivers, GPU housekeeping
tests/             unit and GPU tests
docs/DESIGN.md     how Veer works
```

## Contributing

Issues and pull requests are welcome. Reports from vLLM releases, models and GPUs not listed above are especially
useful; please include the run's `router_phases.jsonl` and the engine logs. A pull request should pass the tests above,
and a change to the shims should name the vLLM releases it was verified in.

## License

See [LICENSE.md](LICENSE.md).
