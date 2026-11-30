# Veer design

Veer upgrades a serving vLLM instance to a new vLLM release without reloading model weights and without
losing the KV cache of running requests. This document describes the processes, who owns which memory, how
an upgrade proceeds, and how compatibility is decided. The vLLM internals Veer relies on are in
`veer/vllm_adapter/shims/`, with a comment per patch.

## 1. Processes

```
              clients / load generator
                        |  token-level HTTP API
                  +-----v------+
                  |   router   |  per-request token state, upgrade orchestration
                  +--+------+--+
       old release   |      |   new release
          +----------v-+  +-v----------+
          | driver     |  | driver     |  vLLM's public AsyncLLM API + control endpoints
          | vLLM X     |  | vLLM Y     |  Veer adapter loaded as a vLLM plugin
          +------+-----+  +-----+------+
                 |  file descriptors over a Unix socket (SCM_RIGHTS)
          +------v--------------v------+
          | keeper (one per GPU)       |  owns weight and KV memory, never imports vLLM
          +----------------------------+
```

| Process | Python environment | Responsibility |
|---|---|---|
| keeper, one per GPU (`veer/keeper.py`) | tools (`.venv`) | Creates GPU memory with `cuMemCreate`, exports it as file descriptors, stores small JSON metadata (weight table, KV descriptor). Never maps the memory, never imports vLLM, never needs upgrading. |
| router (`veer/router.py`, `veer/upgrade.py`) | tools | Token-level API for clients. Records each request's prompt tokens, emitted tokens and sampling parameters; forwards every token to its client exactly once; runs the upgrade. |
| driver, one per vLLM instance (`veer/driver.py`) | that release's env | Runs vLLM through `AsyncLLM` with token prompts; exposes generate and control endpoints. |
| vLLM engine core and workers | that release's env | Started by `AsyncLLM`. The adapter (`veer/vllm_adapter/`) is loaded through the `vllm.general_plugins` entry point and `worker_cls`. |

Prompts are tokenized by the load generator; engines are token-in, token-out.

## 2. Memory ownership

- **Weights** live in keeper allocations. The first engine (role `fresh`) loads them from disk into keeper
  memory and publishes a weight table. Every later engine (role `attach`) maps them read-only and binds
  tensors by name, shape, dtype and stride. No copy, no load.
- **KV cache** lives in keeper allocations built from fixed-size chunks. Exactly one engine maps it read-write
  at a time.
- **Scratch-first attach.** An attaching engine first maps its whole KV address range to one scratch chunk
  aliased across the range, so vLLM's zero-fill, profiling and warm-up write nothing live.
- **Activation.** Before the switch, the same virtual addresses are remapped to the live chunks. Addresses
  never change after CUDA-graph capture, so captured graphs stay valid.
- **Single writer.** Before activation the new engine pins every block of its pool, so it can allocate and
  write none until the handover gives it the old engine's requests.
- **Static headroom.** The new engine needs GPU memory of its own (context, activations, CUDA graphs). The KV
  pool has a fixed size (`num_gpu_blocks_override`), smaller than vLLM would choose, so that this memory is
  always free: the new engine starts in it without touching the old one. Every method of an experiment uses
  the same pool, so the comparison is fair; the price is the KV capacity given up (10% at Qwen3-30B-A3B-FP8, TP=4, on
  24 GB GPUs; 3.2% at DeepSeek-V4-Flash on GH200).
- **CUDA graphs** are captured for batches of up to a fixed size (`compilation_config.max_cudagraph_capture_size`,
  128 in the experiments; vLLM's default is 512), the same for both releases and every method. Fewer graphs
  shorten the new release's preparation and take less memory; larger batches run without a graph. One compile
  cache per release.

## 3. One upgrade (`shadow` in `veer/upgrade.py`)

1. **Preflight.** Once the old release serves, the router builds the new release's model on the meta device
   (no GPU memory) to check the weight table and predict the KV layout. The verdict (full reuse, weights only,
   nothing) picks the path before any engine starts.
2. **Start the new release** in the `attach` role, in the headroom: weights bound read-only; vLLM's CUDA-graph
   memory profiling skipped (the keeper fixes the KV size); compiled code loaded from vLLM's compile cache;
   CUDA graphs captured up to the configured size.
3. **GPU turns on demand** (`upgrade.Gate`; `prepare_gate: {mode, r_tpot, lease_s, wait_s, stall_s, slow_x}`; mode
   `paced` by default, `adaptive`, or `prepare_gate: false` for co-running throughout). In `adaptive` mode the new
   release co-runs with the old one (turns granted at once, the old release never stopped) until clients' mean time per
   token over the last 2 s exceeds `slow_x` (8) times its mean over the 30 s before the trigger. The rule is relative,
   so one rule fits every model and workload. A request waiting over `wait_s` (1.5 s) for its first token, or a decoding
   request waiting over `stall_s` (1.0 s) for its next one, are absolute backstops; without decoding traffic before the
   trigger only they apply. Then every later turn is paced as below (`gate_engaged`), until the upgrade ends. Two
   releases that time-share GPUs slow each other far more than their share, most of all with tensor
   parallelism, where every step synchronizes all GPUs. So the new release's start-up asks for the GPUs around
   each piece of GPU work: vLLM's profile run, its warm-up runs, and each CUDA graph's warm-up and capture.
   Every rank asks at the same point; when all have asked, the old release stops at its next step boundary
   (the first half of the freeze), the new release runs alone, synchronizes, and the old release resumes.
   Outside these turns the new release is never stopped, so its CPU work (process start, loading compiled
   code, Python) overlaps serving. Grant rule: a turn of w seconds adds w to one gap of every stream, so the
   old release serves at least w / r between turns (time per token grows by at most 1 + r), longer, up to
   3 w / r, while a request has waited over 1 s for its first token. A turn not done within max(60 s, 3 w)
   kills the new release (lease), and the upgrade falls back to `cold`. Stopping the old release's processes
   (SIGSTOP) is only a backstop if it does not reach a step boundary within 0.5 s. Most turns are one CUDA
   graph; the longest is vLLM's profile run, whose first forward pass also loads the compiled code.
4. **Prepare.** The router warms what vLLM's own warm-up does not (sampling kernels, a prefill over a cached
   prefix; two 4-token requests, outside turns: Triton compiles the sampling kernels on the CPU first), resets the new engine's prefix cache, pins every block of its pool, and activates (maps the live KV).
5. **Switch**, as soon as the new release is prepared (or on a separate trigger).
   - *Hold* new arrivals in the router.
   - *Freeze* the old engine between two engine steps. With asynchronous scheduling a batch may still be
     in flight: the freeze returns "not yet" until that batch has finished, then synchronizes every rank's
     device and exports each unfinished request (prompt, output so far, computed tokens, block ids of every
     KV cache group).
   - *Inject.* The new engine takes ownership of every moved request's blocks, including the partial last
     block (one KV cache group: also registered in its prefix cache with its own hasher).
   - *Release.* Each moved request is admitted as a request whose KV is already computed, so its next token
     costs one decode step. Tokens produced before the freeze that never reached the client are delivered
     exactly once. Requests that were decoding continue first; others and new arrivals follow.
6. **Retire.** The old engine is detached from the KV and killed.

Failure handling: if anything fails in the switch before the release, the old engine is unfrozen and the
requests continue there (rollback). If the old engine dies after the freeze, the
adoption completes from the exported records. If it dies before its records are out, the prepared new engine
replays every request from what its client already has. If the new release cannot start or does not match,
the upgrade falls back to `cold`. Every path is logged in
`router_phases.jsonl`.

## 4. Baselines and other modes

| Mode | Keeper | What it does |
|---|---|---|
| `drain` (Restart with Drain) | no | hold arrivals, wait for running requests to finish, kill old, start new, release |
| `restart` (Restart with Recompute) | no | hold, kill old, start new, replay each interrupted request from the router's token state |
| `ckpt` (Restart with KV Migration) | yes | save the KV pool to host DRAM, kill old, start new, restore it |
| `steady`, `steady-keeper` | no / yes | no upgrade; stock vLLM or keeper-backed serving |
| `shadow` | yes | Veer, as in section 3 |
| `shadow-nokv` | yes | as `shadow` but moved requests recompute their KV |
| `cold`, `cold-nokv` | yes | kill old first, then start new on the kept weights (and KV) |

## 5. Compatibility and fallback

- Old and new engine must agree on model and revision, dtype, block size, `max_model_len` and tensor parallel
  size, and on KV dtype and block count (the new engine is given the old one's, from the keeper) unless the
  operator changes them at the upgrade with `new_engine_args`, which every role of the new release starts with.
  Prefix caching must be on. The prefix-cache hash may differ: the new engine computes its own hashes.
- **Weights:** every tensor of the new model must match the weight table. Otherwise the upgrade falls back
  to loading from disk.
- **KV:** the new engine's KV descriptor (layout and semantics: attention backend, KV dtype, block size)
  must equal the stored one, or be one the translation kernels can produce (`veer/kvxlate`). Otherwise
  weights are reused and KV is recomputed.
- **KV translation:** the running requests' KV is moved into the new layout inside the pause, by a zero-copy
  remap or by copy kernels in memory-bounded waves. KV BF16 -> FP8 (e4m3), set by the operator, converts with
  vLLM's own rounding (round to nearest even, saturate at +-448, the engine's KV scale of 1.0), and the new release
  gets the same KV memory, so twice the blocks. Refused, with the reason logged: a block size change, FP8 -> BF16
  when the larger target does not fit or the FP8 KV scales are not 1.0, checkpoints that ship their own KV scales,
  packed and other KV formats.
- The attaching engine's own checks are the final word; a difference they find overrides the preflight.
- Every fallback is logged with its reason. There are no silent fallbacks.

## 6. Tensor parallelism

One keeper per GPU. Every worker rank binds its own weights and KV; freeze, device sync, checksum, activate
and detach go to all ranks through `collective_rpc`, and every rank's result is checked.

## 7. Limits

One engine on one node; single writer enforced in software, not by GPU memory protection; KV layouts that differ
between releases and BF16 -> FP8 KV are translated where the preflight can, and refused otherwise. The remaining cost is
preparation: the new release starts on GPUs that serve, so the old release pauses once per GPU turn while the new release
prepares; a turn holds the GPUs also for any CPU work inside it (with a cold compile cache, compilation),
and a new release that hangs in a turn stalls the old one until its lease expires; and the fixed KV pool gives up
capacity permanently to keep the headroom free.
