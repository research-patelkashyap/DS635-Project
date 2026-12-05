#!/usr/bin/env python3
"""
analyze_traces.py — turn layer_tracer CSVs into "where did each layer go" answers.

  python3 analyze_traces.py traces/            # writes into traces/report/

Outputs
  report/summary.md                 run table + per-layer device map + op time share
  report/sonar__<run>.png           layer-vs-time "sonar" picture of prefill and one decode step
  report/compare_decode_layers.png  per-layer decode time, every model, one panel per offload setting
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Categorical slots in fixed order (validated: CVD + normal-vision separation pass).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CPU_COLOR = SERIES[1]           # CPU is always orange; GPU devices take blue, aqua, ...

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlecolor": TEXT, "legend.frameon": False,
})


def device_of(buf: str) -> str:
    """Buffer name -> device. 'CUDA0', 'CUDA_Host' (pinned RAM), 'CPU', 'Metal', 'Vulkan0'..."""
    b = str(buf)
    if b in ("none", "nan"):
        return "none"
    if b.upper().startswith("CPU") or b.endswith("_Host") or "Host" in b:
        return "CPU"
    return b


def backend_colors(devices):
    gpus = sorted(d for d in devices if d not in ("CPU", "none"))
    cmap = {"CPU": CPU_COLOR}
    free = [c for c in SERIES if c != CPU_COLOR]
    for i, g in enumerate(gpus):
        cmap[g] = free[i % len(free)]
    return cmap


def ranges(layers):
    """[0,1,2,5,6] -> '0–2, 5–6'"""
    layers = sorted(layers)
    if not layers:
        return "–"
    out, start, prev = [], layers[0], layers[0]
    for x in layers[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(f"{start}" if start == prev else f"{start}–{prev}")
        if x is not None:
            start = prev = x
    return ", ".join(out)


def layer_spans(p: pd.DataFrame) -> pd.DataFrame:
    """Per-layer [start, end] in ms within one pass, plus the layer's device."""
    p = p.copy()
    p["end_us"] = p["chunk_start_us"] + p["dur_us"]
    rows = []
    for layer, g in p[p.layer >= 0].groupby("layer"):
        meas = g[g.measured == 1]
        end = meas["end_us"].max() if len(meas) else g["t_us"].max()
        lo = g[g.name.str.startswith("l_out")]
        dev = lo["device"].iloc[0] if len(lo) else g["device"].mode().iloc[0]
        rows.append(dict(layer=layer, start_ms=g["t_us"].min() / 1e3, end_ms=end / 1e3, device=dev))
    return pd.DataFrame(rows)


def load(trace_dir: Path):
    runs = []
    for csv in sorted(trace_dir.glob("*.csv")):
        js = csv.with_suffix(".json")
        if not js.exists():
            continue
        df = pd.read_csv(csv, keep_default_na=False, na_values=[""])
        df["device"] = df["backend"].map(device_of)
        # time at which each sync-chunk started = issue time of its first node
        df["chunk_start_us"] = df.groupby(["phase", "step", "chunk"])["t_us"].transform("min")
        runs.append((csv.stem, json.loads(js.read_text()), df))
    return runs


def sonar_plot(name, meta, df, cmap, out):
    decode_steps = sorted(df[df.phase == "decode"].step.unique())
    passes = [("prefill", 0, f"prefill · {meta['n_prompt']} tokens")]
    if decode_steps:
        s = decode_steps[len(decode_steps) // 2]     # a mid-run step, past warm-up
        passes.append(("decode", s, f"decode step {s} · 1 token"))

    fig, axes = plt.subplots(1, len(passes), figsize=(5.2 * len(passes), 0.16 * meta["n_layer"] + 2.2),
                             squeeze=False)
    for ax, (ph, st, title) in zip(axes[0], passes):
        p = df[(df.phase == ph) & (df.step == st)]
        sp = layer_spans(p)
        for dev, g in sp.groupby("device"):
            ax.barh(g.layer, g.end_ms - g.start_ms, left=g.start_ms, height=0.72,
                    color=cmap.get(dev, TEXT2), edgecolor="white", linewidth=1, label=dev)
        if meta["mode"] == "node":     # node pings inside each layer
            q = p[p.layer >= 0]
            ax.scatter(q.t_us / 1e3, q.layer, s=3, color=TEXT, alpha=0.35, linewidths=0, zorder=3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("time within pass (ms)")
        ax.set_ylabel("layer")
        ax.invert_yaxis()
        ax.set_xlim(left=0)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(l), fontsize=9)
    fig.suptitle(f"{meta['label']}  ·  ngl={meta['ngl_requested']}  ·  {meta['mode']} mode",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    trace_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "traces")
    runs = load(trace_dir)
    if not runs:
        sys.exit(f"no traces in {trace_dir}")
    rep = trace_dir / "report"
    rep.mkdir(exist_ok=True)

    all_devices = set().union(*(set(df.device) for _, _, df in runs))
    cmap = backend_colors(all_devices)
    model_order = sorted({m["label"] for _, m, _ in runs})
    model_color = {m: SERIES[i % len(SERIES)] for i, m in enumerate(model_order)}

    md = ["# Layer sonar report\n",
          "| model | ngl | mode | layers | where the layers ran | device switches / decode pass | prefill ms | decode ms/token |",
          "|---|---|---|---|---|---|---|---|"]
    per_layer = []      # for the comparison plot
    op_tables = []

    for name, meta, df in runs:
        dec = df[df.phase == "decode"]
        ref = dec[dec.step == dec.step.max()] if len(dec) else df[df.phase == "prefill"]

        # where did each layer go
        lo = ref[ref.name.str.match(r"^l_out-\d+$")]
        placement = lo.groupby("device")["layer"].apply(list).to_dict()
        where = "; ".join(f"{d}: {ranges(ls)}" for d, ls in sorted(placement.items()))

        # how often execution hops between devices inside one decode pass
        seq = ref[ref.device != "none"].sort_values("node")["device"].tolist()
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)

        md.append(f"| {meta['label']} | {meta['ngl_requested']} | {meta['mode']} | {meta['n_layer']} | {where} "
                  f"| {switches} | {meta['prefill_ms']:.1f} | {meta['decode_ms_per_token']:.2f} |")

        # per-layer decode time, averaged over steps 2.. (step 1 warms caches)
        steps = [s for s in sorted(dec.step.unique()) if s > 1] or sorted(dec.step.unique())
        spans = [layer_spans(dec[dec.step == s]).assign(step=s) for s in steps]
        if spans:
            sp = pd.concat(spans)
            sp["ms"] = sp.end_ms - sp.start_ms
            avg = sp.groupby("layer")["ms"].mean().reset_index()
            avg["label"], avg["ngl"], avg["mode"] = meta["label"], meta["ngl_requested"], meta["mode"]
            per_layer.append(avg)

        # op time share (node mode only: every node has its own duration)
        if meta["mode"] == "node":
            m = dec[dec.measured == 1]
            share = (m.groupby("op")["dur_us"].sum() / m["dur_us"].sum() * 100).sort_values(ascending=False)
            op_tables.append((meta, share.head(6)))

        sonar_plot(name, meta, df, cmap, rep / f"sonar__{name}.png")

    if op_tables:
        md += ["\n## Decode time by op (node mode; observer effect inflates small ops)\n"]
        for meta, share in op_tables:
            md.append(f"**{meta['label']} · ngl={meta['ngl_requested']}** — " +
                      ", ".join(f"{op} {v:.0f}%" for op, v in share.items()))

    md += ["\n## Notes",
           "- *layer mode* syncs once per layer: per-layer times are close to real speed.",
           "- *node mode* syncs after every node: good for exact order and placement, slower than reality.",
           "- Layer 0's time also includes the token-embedding lookup that runs just before it.",
           "- A *device switch* is a point where activations cross between CPU and GPU (a graph split)."]
    (rep / "summary.md").write_text("\n".join(md) + "\n")

    # comparison: per-layer decode time, small multiples by ngl, one line per model
    if per_layer:
        pl = pd.concat(per_layer)
        # one line per (model, ngl): prefer layer mode (realistic speed) over node mode
        pl["rank"] = (pl["mode"] != "layer").astype(int)
        best = pl.groupby(["label", "ngl"])["rank"].transform("min")
        pl = pl[pl["rank"] == best]
        ngls = sorted(pl.ngl.unique(), key=lambda v: -float(v) if float(v) >= 0 else -1e9)
        fig, axes = plt.subplots(1, len(ngls), figsize=(4.6 * len(ngls), 3.4), squeeze=False, sharey=False)
        for ax, ngl in zip(axes[0], ngls):
            sub = pl[pl.ngl == ngl]
            for lab in model_order:
                g = sub[sub.label == lab].sort_values("layer")
                if g.empty:
                    continue
                ax.plot(g.layer, g.ms, color=model_color[lab], linewidth=2, marker="o", markersize=3, label=lab)
                ax.annotate(lab, (g.layer.iloc[-1], g.ms.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=8, color=TEXT, va="center")
            title = {"-1": "all layers on GPU", "0": "CPU only"}.get(str(ngl), f"ngl = {ngl}")
            ax.set_title(title, loc="left")
            ax.set_xlabel("layer")
            ax.set_ylabel("ms per layer (decode)")
            ax.set_ylim(bottom=0)
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", ncol=min(4, len(l)))
        fig.suptitle("Per-layer decode time", x=0.01, ha="left", color=TEXT, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(rep / "compare_decode_layers.png", dpi=150)
        plt.close(fig)

    print(f"report written to {rep}/")
    print("\n".join(md[:len(runs) + 3]))


if __name__ == "__main__":
    main()
