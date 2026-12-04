"""Force-task evaluation, step 4: tables and scores over all strike runs (README section 29).

Reads every <dir>/*.json written by run_strike_eval.py (strike goals only), and for each policy, hammer, fixture and
commanded speed v* reports: how many envs lifted the hammer, reached the top pose, struck (first contact after the
start), touched the fixture before the strike, dropped the hammer; the face's normal speed at contact v_c (finite
difference); the gauge impulse J100 (100 ms from contact, section 29.1), peak and sustained push force; the nail's
driven depth and how far from the nail the face landed.

Scores (the project's question is whether velocity information helps tasks that need a given force):
- speed following: per policy, v_c regressed on v* (slope 1 = the contact speed follows the command, 0 = it ignores it)
  and the median |v_c - v*| / v*;
- impulse: one impulse-speed curve per hammer and fixture, J100 = a v_c + b fitted to all strikes of all policies
  pooled (a property of hammer, grip and gauge, not of one policy); the target J*(v*) = a v* + b; a strike succeeds
  if |J100 - J*| <= 15% J* (Leo's force tolerance). Rates are over all envs (no strike = failure) and over strikes.
- nail: a strike succeeds if the face lands within 1.2 cm of the nail (Leo's) and the depth driven within 100 ms of
  contact (the impact; a sustained push above the 2 N hold keeps driving it later) is within 15% of the depth-speed
  curve (fitted the same way) at v*.

    python finetune_velocity/force_eval/summarize_strike_eval.py [evals/strike]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL = 0.15
NAIL_OFFSET = 0.012


def load(d: Path):
    runs = []
    for f in sorted(d.glob("*.json")):
        try:
            j = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        s = j.get("summary", {})
        if s.get("goals") != "strike" or s.get("plain_env"):
            continue
        runs.append(j)
    return runs


def fit(v, y):
    """y = a v + b by least squares; returns a, b, R^2."""
    v, y = np.asarray(v, float), np.asarray(y, float)
    if len(v) < 3 or np.ptp(v) < 1e-6:
        return float("nan"), float("nan"), float("nan")
    a, b = np.polyfit(v, y, 1)
    r2 = 1 - np.sum((y - (a * v + b)) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return float(a), float(b), float(r2)


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def mean_sd(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return (float(np.mean(x)), float(np.std(x))) if x else (float("nan"), float("nan"))


def variant(s):
    v = s["policy"]
    if s.get("beyond", 0):
        v += f" (+{100 * s['beyond']:.0f} cm)"
    return v


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/strike")
    runs = load(d)
    if not runs:
        print(f"no strike runs in {d}")
        return
    lines = [f"# Strike evaluation summary ({len(runs)} runs from {d})", ""]

    # pooled curves per hammer and fixture: impulse (gauge) or driven depth (nail) against the contact speed
    curves = {}
    for (hammer, fixture), group in sorted(_group(runs, lambda s: (s["hammer"], s["fixture"])).items()):
        key = "J100" if fixture == "gauge" else "nail_depth_100"
        pts = [(e["contact_speed"], e[key]) for j in group for e in j["envs"]
               if e.get("contact") and e.get("contact_speed") is not None and e.get(key) is not None
               and (fixture == "nail" or e.get("J100_complete", True))]
        a, b, r2 = fit([p[0] for p in pts], [p[1] for p in pts])
        curves[(hammer, fixture)] = (key, a, b, r2, len(pts))
    lines += ["## Pooled curves (all policies' strikes): y = a v_c + b", "",
              "| hammer | fixture | y | a | b | R² | strikes |", "|---|---|---|---|---|---|---|"]
    for (hammer, fixture), (key, a, b, r2, n) in curves.items():
        lines.append(f"| {hammer} | {fixture} | {key} | {a:.4f} | {b:.4f} | {r2:.2f} | {n} |")
    lines.append("")

    # per run
    rows = []
    for j in runs:
        s, envs = j["summary"], j["envs"]
        key, a, b, _, _ = curves[(s["hammer"], s["fixture"])]
        target = a * s["speed"] + b if np.isfinite(a) else float("nan")
        strikes = [e for e in envs if e.get("contact")]
        ok = []
        for e in strikes:
            y = e.get(key)
            good = y is not None and np.isfinite(target) and target > 0 and abs(y - target) <= TOL * target
            if s["fixture"] == "nail":
                good = good and e.get("face_offset_xy", 1.0) <= NAIL_OFFSET
            ok.append(bool(good))
        vc = [e.get("contact_speed") for e in strikes]
        rows.append({
            "policy": variant(s), "hammer": s["hammer"], "fixture": s["fixture"], "v": s["speed"], "n": len(envs),
            "lifted": np.mean([e.get("lifted", False) for e in envs]),
            "top": np.mean([e.get("started", False) for e in envs]),
            "strike": len(strikes) / len(envs),
            "early": np.mean([e.get("early_contact", False) for e in envs]),
            "dropped": np.mean([e.get("dropped", False) for e in envs]),
            "vc": med(vc), "verr": med([abs(v - s["speed"]) / s["speed"] for v in vc if v is not None]),
            "J": mean_sd([e.get("J100") for e in strikes]), "peak": med([e.get("peak_force") for e in strikes]),
            "push": med([e.get("push_force") for e in strikes]), "depth": mean_sd([e.get("nail_depth_100") for e in strikes]),
            "depth_end": med([e.get("nail_depth") for e in strikes]),
            "offset": med([e.get("face_offset_xy") for e in strikes]), "target": target,
            "succ_all": sum(ok) / len(envs), "succ_strikes": (sum(ok) / len(ok)) if ok else float("nan"),
            "vcs": [(s["speed"], v) for v in vc if v is not None],
        })

    for fixture in ("gauge", "nail"):
        sel = [r for r in rows if r["fixture"] == fixture]
        if not sel:
            continue
        gauge = fixture == "gauge"
        y = "J100 (N·s)" if gauge else "depth at 100 ms (mm)"
        extra = "peak N | push N" if gauge else "depth at 0.5 s (mm) | –"
        lines += [f"## {fixture}", "",
                  f"| policy | hammer | v* | envs | lifted | top | strike | early | dropped | v_c (med) | "
                  f"\\|v_c−v*\\|/v* | {y} | target | {extra} | offset cm | success (all / strikes) |",
                  "|" + "---|" * 17]
        for r in sorted(sel, key=lambda r: (r["hammer"], r["policy"], r["v"])):
            val = r["J"] if gauge else tuple(1000 * x for x in r["depth"])
            tgt = r["target"] if gauge else 1000 * r["target"]
            ext = f"{r['peak']:.2f} | {r['push']:.2f}" if gauge else f"{1000 * r['depth_end']:.2f} | –"
            lines.append(
                f"| {r['policy']} | {r['hammer']} | {r['v']:.1f} | {r['n']} | {r['lifted']:.2f} | {r['top']:.2f} | "
                f"{r['strike']:.2f} | {r['early']:.2f} | {r['dropped']:.2f} | {r['vc']:.3f} | {r['verr']:.2f} | "
                f"{val[0]:.4f} ± {val[1]:.4f} | {tgt:.4f} | {ext} | "
                f"{100 * r['offset']:.1f} | {r['succ_all']:.2f} / {r['succ_strikes']:.2f} |")
        lines.append("")

    # speed following and overall success per policy, hammer, fixture
    lines += ["## Per policy: does the contact speed follow v*, and how often is the target met", "",
              "| policy | hammer | fixture | slope of v_c on v* | median \\|v_c−v*\\|/v* | strikes | success (all envs) |",
              "|---|---|---|---|---|---|---|"]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["hammer"], r["fixture"])].append(r)
    for (pol, hammer, fixture), rs in sorted(agg.items()):
        pts = [p for r in rs for p in r["vcs"]]
        slope = fit([p[0] for p in pts], [p[1] for p in pts])[0]
        verr = med([abs(v - vs) / vs for vs, v in pts])
        n_env = sum(r["n"] for r in rs)
        succ = sum(r["succ_all"] * r["n"] for r in rs) / n_env
        lines.append(f"| {pol} | {hammer} | {fixture} | {slope:.2f} | {verr:.2f} | {len(pts)} | {succ:.2f} |")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    (d / "summary.md").write_text(text + "\n")
    (d / "summary.json").write_text(json.dumps(
        {"curves": {f"{h}/{f}": c for (h, f), c in curves.items()},
         "rows": [{k: v for k, v in r.items() if k != "vcs"} for r in rows]}, indent=1, default=float))
    print(f"\nwrote {d / 'summary.md'} and {d / 'summary.json'}")


def _group(runs, key):
    g = defaultdict(list)
    for j in runs:
        g[key(j["summary"])].append(j)
    return g


if __name__ == "__main__":
    main()
