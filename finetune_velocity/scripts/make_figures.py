"""Rebuild the report's Isaac Gym tables and the momentum figure from saved evaluation results (CPU only).

    python finetune_velocity/scripts/make_figures.py                       # from finetune_velocity/results
    python finetune_velocity/scripts/make_figures.py --strike evals/strike_eval --dextoolbench evals/ft_released ...

Prints Table VI (strike, per policy and hammer), Table VII (DexToolBench per category) and, if play logs are given,
Table VIII (reference tracking); writes the momentum figure (Fig. 7) to <out>/fig_strike_momentum.png.
In the saved results, V5 is named v41 and the released policy's DexToolBench run ft_pretrained (their run names).
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FV = Path(__file__).resolve().parents[1]
RESULTS = FV / "results"
MALLET_KG = 0.333
NAMES = {"released": "SimToolReal", "released (+2 cm)": "SimToolReal, goal +2 cm", "v4": "V4", "v41": "V5 (ours)",
         "v5": "V5 (ours)"}
STYLE = {"V5 (ours)": dict(color="#D55E00", lw=2.0, ms=5, zorder=4), "V4": dict(color="#7F9FBF", lw=1.2, ms=4),
         "SimToolReal, goal +2 cm": dict(color="#A6A6A6", lw=1.2, ms=4, ls="--"),
         "SimToolReal": dict(color="#4D4D4D", lw=1.2, ms=4)}


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def strike(d: Path, out: Path):
    section(f"Table VI: strike evaluation ({d})")
    # summarize_strike_eval prints the tables and (re)writes <d>/summary.md and summary.json
    subprocess.run([sys.executable, str(FV / "force_eval" / "summarize_strike_eval.py"), os.path.relpath(d)], check=True)
    rows = [r for r in json.loads((d / "summary.json").read_text())
            if r["hammer"] == "mallet_hammer" and r["fixture"] == "gauge"]
    series = {}
    for r in rows:
        name = NAMES.get(r["policy"], r["policy"])
        series.setdefault(name, []).append((r["v"], r["p"]))
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    ax.plot([0.185, 0.405], [MALLET_KG * 0.185, MALLET_KG * 0.405], color="#AAAAAA", lw=1.0, ls=":", zorder=1)
    ax.text(0.398, 0.1065, r"ideal: $m\,v^*$", color="#777777", fontsize=7, ha="right", va="center")
    order = [n for n in STYLE if n in series] + [n for n in series if n not in STYLE]
    for name in order:
        pts = sorted(p for p in series[name] if not math.isnan(p[1]))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name, **STYLE.get(name, {}))
    ax.set_xticks([0.2, 0.3, 0.4])
    ax.set_xlim(0.185, 0.405)
    ax.set_ylim(0, 0.16)
    ax.set_xlabel("commanded impact speed $v^*$ (m/s)")
    ax.set_ylabel(r"momentum at contact (N$\cdot$s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=7, frameon=False, handlelength=1.8, labelspacing=0.3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_strike_momentum.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out / 'fig_strike_momentum.png'} (medians over the episodes of each setting)")


def dextoolbench(dirs):
    section("Table VII: DexToolBench success per category")
    sys.path.insert(0, str(FV))
    from run_dextoolbench_eval import summarize  # noqa: E402
    for d in dirs:
        print(summarize(Path(os.path.relpath(d))).split("\n  per pair:")[0])


def tracking(logs):
    section("Table VIII: reference tracking in deterministic play")
    subprocess.run([sys.executable, str(FV / "tools" / "summarize_play.py"), *map(os.path.relpath, logs)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strike", type=Path, default=RESULTS / "strike_eval")
    ap.add_argument("--dextoolbench", type=Path, nargs="*",
                    default=[RESULTS / "dextoolbench" / n for n in ("ft_pretrained", "ft_v2", "ft_v4", "ft_v41")])
    ap.add_argument("--tracking", type=Path, nargs="*", default=sorted((RESULTS / "tracking").glob("*.out")))
    ap.add_argument("--out", type=Path, default=Path("evals/figures"))
    args = ap.parse_args()
    strike(args.strike, args.out)
    dextoolbench(args.dextoolbench)
    if args.tracking:
        tracking(args.tracking)


if __name__ == "__main__":
    main()
