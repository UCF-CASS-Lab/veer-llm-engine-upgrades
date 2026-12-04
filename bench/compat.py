"""Which consecutive vLLM releases could reuse the previous release's GPU state (CPU only, no keeper).

    python -m bench.compat assets/Qwen3-4B 0.20.2 0.21.0 ... 0.31.0   # oldest first; envs from configs/envs.yaml
    python -m bench.compat results/<date>_release-compat               # compare and draw again

Each release's fingerprint comes from scripts/release_fingerprint.py, run in that release's env. A pair is
judged as the preflight judges it (veer/vllm_adapter/preflight.py, kv.weight_mismatches): weights are
reusable unless the new release has a tensor the old one lacks, a tensor changed shape or dtype, or an old
tensor's module is gone; KV is reusable unless its allocation, block size, attention backend, dtype or
layout changed. Not covered here: one KV layer's shape and a layout the release resolves only inside a
running engine; the attach engine checks those on the GPU.
"""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})  # TrueType in the PDF
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from bench.plot import INK, MODE_COLOR, ROOT, SURFACE  # noqa: E402

VERDICT = {"full": "weights + KV", "weights": "weights only", "none": "nothing", "unknown": "not evaluated"}


def compare(old: dict, new: dict) -> dict:
    ow, nw = old["weights"], new["weights"]
    weights = [f"{n}: not in the old release" for n in nw if n not in ow]
    weights += [f"{n}: {ow[n][:2]} -> {nw[n][:2]}" for n in nw if n in ow and ow[n][:2] != nw[n][:2]]
    weights += [f"{n}: module gone" for n in ow if n.rpartition(".")[0] not in new["modules"]]
    ok, nk = dict(old["kv"]), dict(new["kv"])
    if "unresolved" in (ok["layout"], nk["layout"]):  # resolved only in an engine core; checked at attach
        ok.pop("layout"), nk.pop("layout")
    kv = [f"{k}: {ok[k]} -> {nk[k]}" for k in nk if ok[k] != nk[k]]
    # the checkpoint's weights: registered parameters, by name, shape and dtype
    real = lambda fp: {n: v[:2] for n, v in fp["weights"].items() if v[2] == "param"}  # noqa: E731
    return {"pair": f"{old['vllm']} -> {new['vllm']}", "parameters_same": real(old) == real(new),
            "weights": weights, "kv": kv, "internals_missing": [k for k, v in new["internals"].items() if not v],
            "reuse": "none" if weights else "weights" if kv else "full"}


GOOD, BAD, PART, UNKNOWN = "#cfe3f7", "#e8552d", "#f2b84b", "#e4e4e4"
ROWS = [("Model weights", lambda p: p["parameters_same"]),          # the checkpoint's parameters: names, shapes, dtypes
        ("Other model tensors", lambda p: not p["weights"]),          # tensors the engine's own layers create: none new
        ("KV cache format", lambda p: not p["kv"])]                    # engine, pool allocation, block size, backend, dtype


def draw(pairs: list[dict], path: Path) -> None:
    """One column per upgrade to the next release, oldest left. Three rows say what stayed the same on the GPU
    (blue) or changed (red); the last row is the preflight's verdict. Grey: not evaluated (see `why`). Every
    change is named above its column."""
    n = len(pairs)
    known = [p for p in pairs if p["reuse"] != "unknown"]
    fig, ax = plt.subplots(figsize=(3.35, 2.0), facecolor="white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.30, right=0.915, top=0.86, bottom=0.32)
    cell = lambda x, y, color, h=0.84, **kw: ax.add_patch(plt.Rectangle((x + 0.06, y + (1 - h) / 2), 0.88, h, color=color, lw=0, **kw))
    for y, (label, test) in enumerate(ROWS):
        for x, p in enumerate(pairs):
            cell(x, y, UNKNOWN if p["reuse"] == "unknown" else GOOD if test(p) else BAD)
        ax.text(n + 0.6, y + 0.5, f"{sum(test(p) for p in known)}/{len(known)}", va="center", color=INK, fontsize=6.0)
    verdict = {"full": MODE_COLOR["drain"], "weights": PART, "none": BAD, "unknown": UNKNOWN}
    for x, p in enumerate(pairs):
        cell(x, 3.25, verdict[p["reuse"]], h=0.9)
    ax.text(n + 0.6, 3.75, f"{sum(p['reuse'] == 'full' for p in known)}/{len(known)}", va="center", color=INK, fontsize=6.0,
            fontweight="bold")
    # name the release of every upgrade that is not fully reusable, above its column
    for x, p in enumerate(pairs):
        if p["reuse"] not in ("full", "unknown"):
            ax.text(x + 0.5, -0.12, p["pair"].split(" -> ")[1], ha="center", va="bottom", rotation=90, fontsize=5.4, color=INK)
    ax.set_xlim(0, n)
    ax.set_ylim(4.25, 0)
    ax.set_yticks([0.5, 1.5, 2.5, 3.75], [r[0] for r in ROWS] + ["Reusable in place"], fontsize=6.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    # label the first release of a minor version where there is room, always the newest; mark the years
    name = lambda p: p["pair"].split(" -> ")[1]
    keep, last = [(n - 0.5, name(pairs[-1]))], n - 0.5
    for x in range(n - 2, -1, -1):
        if name(pairs[x]).endswith(".0") and name(pairs[x]).count(".") == 2 and last - (x + 0.5) >= 4:
            keep.append((x + 0.5, name(pairs[x]))); last = x + 0.5
    ax.set_xticks([x for x, _ in keep], [v for _, v in keep], rotation=90, fontsize=5.4)
    years = [p.get("date", "")[:4] for p in pairs]
    starts = [0] + [x for x in range(1, n) if years[x] and years[x] != years[x - 1]] + [n]
    for x in starts[1:-1]:
        ax.plot([x, x], [0, 4.2], color="white", lw=1.6, zorder=3)
        ax.plot([x, x], [0, 4.2], color=INK, lw=0.4, ls=(0, (1, 1.5)), zorder=4)
    for a, b in zip(starts, starts[1:]):
        if years[a] and b - a >= 3:
            ax.text((a + b) / 2, 4.32, years[a], ha="center", va="top", fontsize=5.6, color="#555555")
    ax.set_xlabel("upgrade to each vLLM release, from the one before it", fontsize=6.2, labelpad=1.5)
    ax.tick_params(length=1.5, width=0.4, labelcolor=INK, pad=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    colors = [GOOD, BAD, MODE_COLOR["drain"], PART, BAD] + ([UNKNOWN] if any(p["reuse"] == "unknown" for p in pairs) else [])
    labels = ["same", "changed", "reuse: weights + KV", "weights only", "nothing"] + (["not evaluated"] if len(colors) == 6 else [])
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c, lw=0) for c in colors], labels, loc="lower center", ncol=len(labels), frameon=False,
               fontsize=5.6, handlelength=0.9, handleheight=0.8, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(path, dpi=300)
    plt.close(fig)


RANK = {"none": 0, "weights": 1, "full": 2}


def load(d: Path) -> list[dict]:
    """The upgrades of a result directory, oldest first.
    With releases.json (every release of a window, with its date) and fingerprints per release and model
    (fingerprint_<ver>__<model>.json), an upgrade is judged on every model the *old* release can build and the
    new one too: the weights must match for each of them, and the verdict is the worst over the models.
    Without a common model, `reuse` is "unknown" and `why` says why."""
    if not (d / "releases.json").exists():
        fps = [json.loads(f.read_text()) for f in sorted(d.glob("fingerprint_*.json"))]
        return [compare(a, b) for a, b in zip(fps, fps[1:])]
    rel = json.loads((d / "releases.json").read_text())["releases"]
    fp = {tuple(f.stem.removeprefix("fingerprint_").split("__")): json.loads(f.read_text()) for f in d.glob("fingerprint_*__*.json")}
    models = sorted({m for _, m in fp})
    pairs = []
    for a, b in zip(rel, rel[1:]):
        va, vb = a["version"], b["version"]
        old = [m for m in models if (va, m) in fp]
        both = [m for m in old if (vb, m) in fp]
        if not both:
            pairs.append({"pair": f"{va} -> {vb}", "date": b["date"], "parameters_same": None, "weights": [], "kv": [],
                          "internals_missing": [], "reuse": "unknown", "models": [],
                          "why": f"{va} builds {old or 'none of the models'}; {vb} builds none of them"})
            continue
        per = {m: compare(fp[(va, m)], fp[(vb, m)]) for m in both}
        kv = sorted({x for p in per.values() for x in p["kv"]})
        pairs.append({"pair": f"{va} -> {vb}", "date": b["date"], "parameters_same": all(p["parameters_same"] for p in per.values()),
                      "weights": [f"{m}: {x}" for m, p in per.items() for x in p["weights"]], "kv": kv,
                      "internals_missing": sorted({x for p in per.values() for x in p["internals_missing"]}),
                      "reuse": min((p["reuse"] for p in per.values()), key=RANK.get), "models": both,
                      "models_old_only": [m for m in old if m not in both],
                      "per_model": {m: p["reuse"] for m, p in per.items()}})
    return pairs


def main() -> None:
    if len(sys.argv) == 2:
        d = Path(sys.argv[1])
    else:
        model, versions = sys.argv[1], sys.argv[2:]
        envs = yaml.safe_load((ROOT / "configs" / "envs.yaml").read_text())
        d = ROOT / "results" / f"{date.today().isoformat()}_release-compat"
        d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(versions):
            out = d / f"fingerprint_{i:02d}_{v}.json"
            with open(d / f"fingerprint_{v}.log", "w") as log:
                subprocess.run([str(ROOT / envs[v] / "bin" / "python"), "scripts/release_fingerprint.py", model, str(out)],
                               cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, stdout=log, stderr=log, check=True)
            assert json.loads(out.read_text())["vllm"] == v, f"env {envs[v]} is not vLLM {v}"
    pairs = load(d)
    (d / "summary.json").write_text(json.dumps({"model": "assets/Qwen3-4B", "pairs": pairs}, indent=1))
    figure = ROOT / "docs" / "figures" / "P_fig_compat.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    draw(pairs, figure)
    for p in pairs:
        why = (p["weights"] or p["kv"] or [p.get("why", "")])[0]
        print(f"{p['pair']:18s} reuse: {VERDICT[p['reuse']]:13s} {why[:110]}"
              + (f"  [internals missing: {len(p['internals_missing'])}]" if p["internals_missing"] else ""))
    for key in VERDICT:
        print(f"{VERDICT[key]}: {sum(p['reuse'] == key for p in pairs)} of {len(pairs)}")
    print(f"-> {d}, {figure}")


if __name__ == "__main__":
    main()
