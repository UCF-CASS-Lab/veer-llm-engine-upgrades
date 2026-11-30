"""Figures and tables, generated only from results/ directories.

`run_figures(run_dir)`: per-run figures in <run>/figures/ (called by bench.run):
  timeline.png - token throughput and GPU memory over time (two panels, shared time axis), phases marked;
  latency_cdf.png - TTFT and inter-token latency, steady state vs upgrade window.
`python -m bench.plot report --runs ...`: docs/results.md with F1-F4 (docs/figures/) and T1-T3.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from bench import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Fixed categorical order (validated reference palette): colour follows the mode, never its rank.
MODE_COLOR = {"drain": "#2a78d6", "restart": "#eb6834", "cold": "#1baf7a", "cold-nokv": "#eda100",
              "shadow": "#e87ba4", "shadow-shrink": "#008300",
              "shadow-nokv": "#8a63d2"}
SET_COLOR = {"steady": "#2a78d6", "window": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e4e3dc", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 9})
PHASES = ("hold", "old_killed", "frozen", "activated", "new_ready", "released", "tail_released", "tail_restored", "fallback")


def _mark_phases(ax, phases: list[dict], label: bool) -> None:
    seen, last = set(), -1e9
    for p in phases:
        if p["phase"] in PHASES and "driver" not in p and p["phase"] not in seen and p["t"] >= 0:
            seen.add(p["phase"])
            ax.axvline(p["t"], color=MUTED, linewidth=0.8, linestyle=":")
            if label and p["t"] - last > 2.0:  # skip labels that would overprint the previous one
                last = p["t"]
                ax.text(p["t"], 1.0, " " + p["phase"], transform=ax.get_xaxis_transform(), rotation=90,
                        va="top", ha="left", fontsize=7, color=MUTED)


def run_figures(d) -> None:
    run, s = metrics.load(d), json.loads((d / "summary.json").read_text())
    (d / "figures").mkdir(exist_ok=True)
    color = MODE_COLOR.get(s["mode"], MODE_COLOR["drain"])
    times = metrics.token_times(run["reqs"])
    end = max(times.max(), 1.0)

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 5), height_ratios=[3, 2])
    t, tps = metrics.throughput(times, run["t0"], end)
    a1.plot(t, tps, color=color, linewidth=1)
    a1.set_ylabel("output tokens/s")
    a1.set_title(f"{s['mode']}  {s['old']} → {s['new']}  (seed {s['seed']}, {s['rate_req_s']:.2f} req/s)",
                 loc="left", fontsize=10)
    a1.set_ylim(bottom=0)
    _mark_phases(a1, run["phases"], label=True)
    nv = run["nvml"]
    a2.plot([x["t"] for x in nv], [x["used_mib"] / 1024 for x in nv], color=color)
    a2.set_ylabel("GPU memory used (GiB)")
    a2.set_xlabel("seconds since upgrade trigger")
    a2.set_ylim(bottom=0)
    _mark_phases(a2, run["phases"], label=False)
    fig.tight_layout()
    fig.savefig(d / "figures/timeline.png", dpi=150)
    plt.close(fig)

    upgrade_end = s["upgrade_s"]
    sets = {"steady": [r for r in run["reqs"] if r["events"] and r["t_send"] >= -90 and r["events"][-1][0] < 0],
            "window": [r for r in run["reqs"] if r["events"] and r["t_send"] < upgrade_end + 10 and r["events"][-1][0] >= 0]}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for name, sel in sets.items():
        ttft = np.sort([r["events"][0][0] - r["t_send"] for r in sel])
        itl = np.sort([g for r in sel for g in np.diff([t for t, _ in r["events"]])])
        for ax, xs in zip(axes, (ttft, itl)):
            if len(xs):
                ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=SET_COLOR[name], label=f"{name} (n={len(sel)})")
    for ax, title in zip(axes, ("TTFT (s)", "inter-token latency (s)")):
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.set_ylabel("fraction of samples")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "figures/latency_cdf.png", dpi=150)
    plt.close(fig)


# --- cross-run report ----------------------------------------------------------------

def _runs(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            # group = experiment (config name without its per-seed suffix) and release pair
            name = re.sub(r"-s\d+$", "", yaml.safe_load((d / "config.yaml").read_text())["name"])
            out.append({**s, "dir": d, "pair": f"{name} {s['old']}→{s['new']}"})
    return out


def _fmt(x, nd=1) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _pairs(runs: list[dict]) -> list[str]:
    return sorted({r["pair"] for r in runs})


def _modes(runs: list[dict]) -> list[str]:
    return [m for m in MODE_COLOR if any(r["mode"] == m for r in runs)]


def fig_gap(runs: list[dict], path: Path) -> None:
    """F2: service gap and time to full capacity per mode × pair (dots = seeds, bar = mean)."""
    pairs, modes = _pairs(runs), _modes(runs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labeled: set[str] = set()
    for ax, key, label in ((axes[0], "service_gap_s", "service gap (s)"),
                           (axes[1], "time_to_full_capacity_s", "time to full capacity (s)")):
        for pi, pair in enumerate(pairs):
            for mi, mode in enumerate(modes):
                xs = [r[key] for r in runs if r["pair"] == pair and r["mode"] == mode and r[key] is not None]
                if not xs:
                    continue
                x = pi * (len(modes) + 1) + mi
                ax.bar(x, np.mean(xs), width=0.8, color=MODE_COLOR[mode], alpha=0.35)
                ax.scatter([x] * len(xs), xs, color=MODE_COLOR[mode], s=14, zorder=3,
                           label=None if mode in labeled else mode)
                labeled.add(mode)
        ax.set_xticks([pi * (len(modes) + 1) + (len(modes) - 1) / 2 for pi in range(len(pairs))], pairs, fontsize=8)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


STAGES = [  # F3 segments: (label, start phase, end phase); driver phases are prefixed by "<version>_<role>:"
    ("hold → frozen", "hold", "frozen"), ("drain", "hold", "drained"),
    ("tail capture", "tail_planned", "tail_released"), ("startup: imports", ":driver_start", ":engine_start"),
    ("startup: engine core", ":engine_start", ":load_start"), ("startup: weights", ":load_start", ":load_done"),
    ("startup: KV + profile", ":load_done", ":kv_init_done"), ("startup: warm-up", ":kv_init_done", ":warmup_done"),
    ("activate + inject", "new_ready", "released"),
]


def fig_phases(runs: list[dict], pair: str, path: Path) -> None:
    """F3: mean phase breakdown per mode for one pair (seconds after the trigger, as horizontal spans)."""
    modes = [m for m in _modes(runs) if any(r["pair"] == pair and r["mode"] == m for r in runs)]
    fig, ax = plt.subplots(figsize=(9, 0.6 + 0.55 * len(modes)))
    for i, mode in enumerate(modes):
        sel = [r for r in runs if r["pair"] == pair and r["mode"] == mode]
        ph = {k: np.mean([r["phases"].get(k, np.nan) for r in sel]) for k in sel[0]["phases"]}
        drv = {k.split(":", 1)[1]: v for k, v in ph.items() if ":" in k and k.split(":")[0].endswith(("attach", "vanilla", "fresh"))}
        ax.barh(i, ph.get("released", ph.get("upgrade_done", 0)), color=MODE_COLOR[mode], alpha=0.25, height=0.7)
        for label, a, b in STAGES:
            ta = drv.get(a[1:]) if a.startswith(":") else ph.get(a)
            tb = drv.get(b[1:]) if b.startswith(":") else ph.get(b)
            if ta is not None and tb is not None and not np.isnan(ta) and not np.isnan(tb) and tb > ta:
                ax.barh(i, tb - ta, left=ta, color=MODE_COLOR[mode], height=0.35, edgecolor=SURFACE, linewidth=1.5)
                if tb - ta > 1.5:
                    ax.text(ta + (tb - ta) / 2, i, label.replace("startup: ", ""), ha="center", va="center",
                            fontsize=6, color=SURFACE)
    ax.set_yticks(range(len(modes)), modes)
    ax.invert_yaxis()
    ax.set_xlabel(f"seconds since trigger ({pair}); wide light bar = until released; "
                  "vanilla engines report only process start and imports")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_latency(runs: list[dict], pair: str, path: Path) -> None:
    """F4: TTFT CDF of requests in the upgrade window, per mode (seed 0), one pair."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for mode in _modes(runs):
        sel = [r for r in runs if r["pair"] == pair and r["mode"] == mode]
        if not sel:
            continue
        run = metrics.load(sel[0]["dir"])
        end = sel[0]["upgrade_s"] + 10
        ttft = np.sort([q["events"][0][0] - q["t_send"] for q in run["reqs"]
                        if q["events"] and q["t_send"] < end and q["events"][-1][0] >= 0])
        ax.plot(ttft, np.arange(1, len(ttft) + 1) / len(ttft), color=MODE_COLOR[mode], label=mode)
    ax.set_xscale("log")
    ax.set_xlabel(f"TTFT in the upgrade window (s), {pair}")
    ax.set_ylabel("fraction of requests")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timelines(runs: list[dict], pair: str, path: Path) -> None:
    """F1: throughput (top) and GPU memory (bottom) over time, one column per mode (seed 0), one pair."""
    modes = [m for m in _modes(runs) if any(r["pair"] == pair and r["mode"] == m for r in runs)]
    fig, axes = plt.subplots(2, len(modes), figsize=(3.2 * len(modes), 4.6), sharex=True, sharey="row", squeeze=False)
    for j, mode in enumerate(modes):
        run = metrics.load([r for r in runs if r["pair"] == pair and r["mode"] == mode][0]["dir"])
        times = metrics.token_times(run["reqs"])
        t, tps = metrics.throughput(times, -60.0, 120.0)
        axes[0][j].plot(t, tps, color=MODE_COLOR[mode], linewidth=1)
        axes[0][j].set_title(mode, fontsize=9)
        nv = [s for s in run["nvml"] if -60 <= s["t"] <= 120]
        axes[1][j].plot([s["t"] for s in nv], [s["used_mib"] / 1024 for s in nv], color=MODE_COLOR[mode])
        axes[1][j].set_xlabel("s since trigger")
        for a in (axes[0][j], axes[1][j]):
            _mark_phases(a, run["phases"], label=False)
    axes[0][0].set_ylabel("output tokens/s")
    axes[1][0].set_ylabel("GPU memory (GiB)")
    fig.suptitle(pair, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table_main(runs: list[dict]) -> str:
    """Per pair × mode, mean over seeds (n = seeds)."""
    keys = [("service_gap_s", "service gap s", 2), ("time_to_full_capacity_s", "to full capacity s", 0),
            ("upgrade_s", "upgrade s", 1), ("stall_p99", "stall p99 s", 2), ("window_ttft_p99", "window TTFT p99 s", 1),
            ("overlap_tpot_p50", "overlap TPOT p50 ms", 1), ("kv_reuse_ratio", "KV reuse", 2),
            ("recomputed_tokens", "recomputed tok", 0), ("mem_peak_extra_mib", "peak extra MiB", 0),
            ("retirement_s", "retirement s", 1), ("slo_attainment", "window SLO", 2)]
    lines = ["| pair | mode | n | " + " | ".join(k[1] for k in keys) + " |", "|" + "---|" * (len(keys) + 3)]
    for pair in _pairs(runs):
        for mode in _modes(runs):
            sel = [r for r in runs if r["pair"] == pair and r["mode"] == mode]
            if not sel:
                continue
            vals = []
            for k, _, nd in keys:
                xs = [r[k] for r in sel if r.get(k) is not None]
                scale = 1000 if k == "overlap_tpot_p50" else 1
                vals.append(_fmt(np.mean(xs) * scale, nd) if xs else "–")
            lines.append(f"| {pair} | {mode} | {len(sel)} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def table_compat(runs: list[dict]) -> str:
    """T1: per pair and keeper mode: weights reused (attach engine bound them), KV reused, fallbacks."""
    lines = ["| pair | mode | weights reused | KV reused | fallback |", "|---|---|---|---|---|"]
    for pair in _pairs(runs):
        for mode in [m for m in _modes(runs) if m not in ("drain", "restart")]:
            sel = [r for r in runs if r["pair"] == pair and r["mode"] == mode]
            if not sel:
                continue
            r = sel[0]
            logs = "".join(p.read_text() for p in r["dir"].glob("driver_*attach.log"))
            fb = [json.loads(l) for l in (r["dir"] / "router_phases.jsonl").read_text().splitlines() if '"fallback"' in l]
            lines.append(f"| {pair} | {mode} | {'yes' if 'weights_bound' in logs else 'no'} | "
                         f"{'yes' if (r.get('kv_reuse_ratio') or 0) > 0 else 'no'} | "
                         f"{'; '.join(f['to'] + ': ' + f['reason'][:80] for f in fb) or '–'} |")
    return "\n".join(lines)


def table_overhead(runs: list[dict], calibrations: list[Path]) -> str:
    """T2: steady-state latency of keeper-backed vs vanilla serving (mean ± sd over seeds), and saturation
    throughput per calibration set (the capacity cost of static headroom compares block counts)."""
    lines = ["| set | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | ITL p99 ms | memory MiB |", "|---|---|---|---|---|---|---|"]
    for mode in ("steady", "steady-keeper"):
        sel = [r for r in runs if r["mode"] == mode]
        if sel:
            cell = lambda k, s=1000: f"{np.mean([r[k] for r in sel]) * s:.1f} ± {np.std([r[k] for r in sel]) * s:.1f}"
            lines.append(f"| {mode} | {len(sel)} | {cell('steady_ttft_p50')} | {cell('steady_tpot_p50')} | "
                         f"{cell('steady_tpot_p99')} | {cell('steady_itl_p99')} | {cell('mem_steady_mib', 1)} |")
    groups: dict[str, list[float]] = {}
    for c in calibrations:
        groups.setdefault(c.name.rsplit("_", 1)[0].split("_", 1)[1], []).append(
            json.loads((c / "calibration.json").read_text())["saturation_tok_s"])
    if groups:
        lines += ["", "| calibration set | n | saturation tok/s |", "|---|---|---|"]
        lines += [f"| {k} | {len(v)} | {np.mean(v):.0f} ± {np.std(v):.0f} |" for k, v in sorted(groups.items())]
    return "\n".join(lines)


def report(dirs: list[Path], out_md: Path, quality: list[Path], overhead: list[Path], calibrations: list[Path]) -> None:
    """docs/results.md and docs/figures/*.png from result directories only."""
    runs = _runs(dirs)
    figs = out_md.parent / "figures"
    figs.mkdir(exist_ok=True)
    fig_gap(runs, figs / "F2_gap.png")
    md = ["# Results", "", "Generated by `python -m bench.plot report ...` from `results/`; do not edit.", "",
          "## Upgrade modes per release pair (means over seeds)", "", table_main(runs), "",
          "![F2](figures/F2_gap.png)", "", "## T1 Compatibility", "", table_compat(runs), ""]
    for pair in _pairs(runs):
        tag = pair.replace("→", "_to_").replace(" ", "_")
        fig_timelines(runs, pair, figs / f"F1_{tag}.png")
        fig_phases(runs, pair, figs / f"F3_{tag}.png")
        fig_latency(runs, pair, figs / f"F4_{tag}.png")
        md += [f"## {pair}", "", f"![F1](figures/F1_{tag}.png)", "", f"![F3](figures/F3_{tag}.png)", "",
               f"![F4](figures/F4_{tag}.png)", ""]
    if overhead or calibrations:
        md += ["## T2 Steady-state overhead and capacity cost", "", table_overhead(_runs(overhead), calibrations), ""]
    if quality:
        md += ["## T3 Correctness (continuation agreement with an uninterrupted run)", "",
               "| run | mode | agreement | identical | diverged before upgrade | diverged after upgrade |",
               "|---|---|---|---|---|---|"]
        for q in quality:
            s = json.loads((q / "summary.json").read_text())
            for mode, v in s.items():
                if mode != "config":
                    md.append(f"| {q.name} | {mode} | {_fmt(v['agreement'], 3)} | {_fmt(v['identical'], 3)} | "
                              f"{_fmt(v['diverged_before_upgrade'], 3)} | {_fmt(v['diverged_after_upgrade'], 3)} |")
        md.append("")
    out_md.write_text("\n".join(md))


def fig_pause(pause_dirs: list[Path], path: Path) -> str:
    """E1: client-visible pause of one moved request against its context length, per mode (median over
    seeds, bars span min-max), log scale; returns a markdown table of the medians."""
    rows = [r for d in pause_dirs for f in sorted(d.glob("summary_*.json")) for r in json.loads(f.read_text())]
    modes = [m for m in MODE_COLOR if any(r["mode"] == m for r in rows)]
    ctxs = sorted({r["context"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    table = ["| context | " + " | ".join(f"{m} pause s (n)" for m in modes) + " |", "|" + "---|" * (len(modes) + 1)]
    med = {}
    for m in modes:
        for c in ctxs:
            xs = [r["pause_s"] for r in rows if r["mode"] == m and r["context"] == c]
            if xs:
                med[m, c] = (float(np.median(xs)), min(xs), max(xs), len(xs))
        pts = [(c, *med[m, c][:3]) for c in ctxs if (m, c) in med]
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                    color=MODE_COLOR[m], marker="o", markersize=5, capsize=2, label=m)
    for c in ctxs:
        table.append(f"| {c} | " + " | ".join(f"{med[m, c][0]:.3f} ({med[m, c][3]})" if (m, c) in med else "–" for m in modes) + " |")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("context of the moved request (tokens)")
    ax.set_ylabel("client-visible pause (s)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return "\n".join(table)


def main() -> None:
    """python -m bench.plot report --runs <dirs> [--quality <dirs>] [--overhead <dirs>] [--calibrations <dirs>]"""
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["report"])
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--quality", nargs="*", type=Path, default=[])
    p.add_argument("--overhead", nargs="*", type=Path, default=[])
    p.add_argument("--calibrations", nargs="*", type=Path, default=[])
    p.add_argument("--pause", nargs="*", type=Path, default=[])
    p.add_argument("--out", type=Path, default=ROOT / "docs/results.md")
    a = p.parse_args()
    report(a.runs, a.out, a.quality, a.overhead, a.calibrations)
    if a.pause:
        (a.out.parent / "figures").mkdir(exist_ok=True)
        table = fig_pause(a.pause, a.out.parent / "figures/E1_pause.png")
        with open(a.out, "a") as f:
            f.write("\n## E1 Pause of one moved request by context (no load)\n\n![E1](figures/E1_pause.png)\n\n" + table + "\n")
    print(f"wrote {a.out} and {a.out.parent / 'figures'}/")


if __name__ == "__main__":
    main()
