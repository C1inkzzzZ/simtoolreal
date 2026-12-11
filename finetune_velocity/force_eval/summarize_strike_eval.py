"""Force-task evaluation: tables and scores over all strike runs (devlog sections 29.3-29.5).

Reads every <dir>/*.json written by run_strike_eval.py (strike goals only). The project's question is whether velocity
information lets a policy strike: arrive at a commanded speed v*, rather than place the hammer. The strike is measured
from the hammer's motion, independent of the fixture and of the pressing after contact (which dominates every fixture
reading at these speeds, devlog section 29.5). Per policy, hammer, fixture and v*:

- rates: reached the top pose, struck (first contact after the start), dropped the hammer after the start, and the
  median time from contact to the drop;
- the strike: contact speed v_c, its error |v_c - v*| / v*, the share of the approach's peak speed (last 5 cm) kept at
  contact, the hammer's momentum at contact m v_c (the impulse the hammer alone delivers when the surface stops it);
- pressing after contact: gauge push 100-200 ms after contact, J100; nail (hold 20 N) depth 100 ms and 0.5 s after
  contact (mostly pressing, see 29.5);
- speed-accurate strikes over all envs: struck with |v_c - v*| <= 15% v* (nail: and the face within 1.2 cm of it).

Per policy: the slope of v_c on v* (1 = follows the command, 0 = ignores it), the median speed error and kept, the
slope of the momentum on v*, the median push, the drop rate and the speed-accurate strike rate.

    python finetune_velocity/force_eval/summarize_strike_eval.py [evals/strike_eval3]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SPEED_TOL = 0.15
NAIL_OFFSET = 0.012


def load(d: Path):
    runs = []
    for f in sorted(d.glob("*.json")):
        try:
            j = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(j, dict) or not isinstance(j.get("summary"), dict):  # e.g. summary.json itself
            continue
        s = j["summary"]
        if s.get("goals") != "strike" or s.get("plain_env"):
            continue
        runs.append(j)
    return runs


def vals(envs, key):
    return [e[key] for e in envs if e.get(key) is not None and np.isfinite(e[key])]


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def mean_sd(x):
    return (float(np.mean(x)), float(np.std(x))) if len(x) else (float("nan"), float("nan"))


def slope(pts):
    pts = [(a, b) for a, b in pts if b is not None and np.isfinite(b)]
    if len(pts) < 3 or np.ptp([p[0] for p in pts]) < 1e-9:
        return float("nan")
    return float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0])


def variant(s):
    return s["policy"] + (f" (+{100 * s['beyond']:.0f} cm)" if s.get("beyond", 0) else "")


def good_strike(e, v_star, fixture):
    ok = (e.get("contact") and e.get("contact_speed") is not None
          and abs(e["contact_speed"] - v_star) <= SPEED_TOL * v_star)
    if ok and fixture == "nail":
        ok = e.get("face_offset_xy", 1.0) <= NAIL_OFFSET
    return bool(ok)


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/strike_eval")
    runs = load(d)
    if not runs:
        print(f"no strike runs in {d}")
        return
    rows = []
    for j in runs:
        s, envs = j["summary"], j["envs"]
        v = s["speed"]
        strikes = [e for e in envs if e.get("contact")]
        vc = vals(strikes, "contact_speed")
        rows.append({
            "policy": variant(s), "hammer": s["hammer"], "fixture": s["fixture"], "v": v, "n": len(envs),
            "hold": s.get("hold"), "top": np.mean([bool(e.get("started")) for e in envs]),
            "strike": len(strikes) / len(envs), "dropped": np.mean([bool(e.get("dropped")) for e in envs]),
            "drop_t": med(vals(envs, "drop_after_contact_s")),
            "vc": med(vc), "verr": med([abs(x - v) / v for x in vc]), "kept": med(vals(strikes, "speed_kept")),
            "p": med(vals(strikes, "momentum")),
            "push": med(vals(strikes, "push_force")),
            "J100": med(vals(strikes, "J100")),
            "d100": mean_sd(vals(strikes, "nail_depth_100")), "d500": med(vals(strikes, "nail_depth")),
            "driven": (np.mean([x > 1e-4 for x in vals(strikes, "nail_depth_100")])
                       if vals(strikes, "nail_depth_100") else float("nan")),
            "offset": med(vals(strikes, "face_offset_xy")),
            "good": np.mean([good_strike(e, v, s["fixture"]) for e in envs]),
            "pts_vc": [(v, x) for x in vc], "pts_kept": [x for x in vals(strikes, "speed_kept")],
            "pts_p": [(v, x) for x in vals(strikes, "momentum")],
            "pts_d": [(v, x) for x in vals(strikes, "nail_depth_100")],
        })

    holds = sorted({r["hold"] for r in rows if r["fixture"] == "nail"})
    lines = [f"# Strike evaluation summary ({len(runs)} runs from {d})", ""]
    sort = lambda r: (r["hammer"], r["policy"], r["v"])  # noqa: E731
    gauge = sorted([r for r in rows if r["fixture"] == "gauge"], key=sort)
    if gauge:
        lines += ["## Force gauge", "",
                  "| policy | hammer | v* | envs | top | strike | dropped | drop after contact (s) | v_c | \\|v_c−v*\\|/v* "
                  "| kept | m·v_c (N·s) | push (N) | J100 (N·s) | speed-accurate strikes |",
                  "|" + "---|" * 15]
        for r in gauge:
            lines.append(
                f"| {r['policy']} | {r['hammer']} | {r['v']:.1f} | {r['n']} | {r['top']:.2f} | {r['strike']:.2f} | "
                f"{r['dropped']:.2f} | {r['drop_t']:.2f} | {r['vc']:.3f} | {r['verr']:.2f} | {r['kept']:.2f} | "
                f"{r['p']:.4f} | {r['push']:.1f} | {r['J100']:.3f} | "
                f"{r['good']:.2f} |")
        lines.append("")
    nail = sorted([r for r in rows if r["fixture"] == "nail"], key=sort)
    if nail:
        lines += [f"## Nail (hold {', '.join(f'{h:g}' for h in holds)} N)", "",
                  "| policy | hammer | v* | envs | top | strike | dropped | v_c | \\|v_c−v*\\|/v* | kept | m·v_c (N·s) | "
                  "driven | depth 100 ms (mm) | depth 0.5 s (mm) | offset (cm) | speed-accurate strikes |",
                  "|" + "---|" * 16]
        for r in nail:
            lines.append(
                f"| {r['policy']} | {r['hammer']} | {r['v']:.1f} | {r['n']} | {r['top']:.2f} | {r['strike']:.2f} | "
                f"{r['dropped']:.2f} | {r['vc']:.3f} | {r['verr']:.2f} | {r['kept']:.2f} | {r['p']:.4f} | "
                f"{r['driven']:.2f} | {1000 * r['d100'][0]:.2f} ± {1000 * r['d100'][1]:.2f} | {1000 * r['d500']:.2f} | "
                f"{100 * r['offset']:.1f} | {r['good']:.2f} |")
        lines.append("")

    lines += ["## Per policy", "",
              "slope of v_c on v*: 1 = the contact speed follows the command, 0 = ignores it. kept: share of the "
              "approach's peak speed still there at contact (1 = no slowing down before contact). Momentum slope: how "
              "much the hammer's momentum at contact grows per m/s of commanded speed.",
              "",
              "| policy | hammer | fixture | slope of v_c on v* | median \\|v_c−v*\\|/v* | median kept | momentum slope "
              "(N·s per m/s) | median push (N) | dropped | speed-accurate strikes (all envs) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["hammer"], r["fixture"])].append(r)
    for (pol, hammer, fixture), rs in sorted(agg.items()):
        pts = [p for r in rs for p in r["pts_vc"]]
        kept = [k for r in rs for k in r["pts_kept"]]
        n_env = sum(r["n"] for r in rs)
        lines.append(
            f"| {pol} | {hammer} | {fixture} | {slope(pts):.2f} | {med([abs(b - a) / a for a, b in pts]):.2f} | "
            f"{med(kept):.2f} | {slope([p for r in rs for p in r['pts_p']]):.3f} | "
            f"{med([r['push'] for r in rs if np.isfinite(r['push'])]) if fixture == 'gauge' else float('nan'):.1f} | "
            f"{sum(r['dropped'] * r['n'] for r in rs) / n_env:.2f} | {sum(r['good'] * r['n'] for r in rs) / n_env:.2f} |")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    (d / "summary.md").write_text(text + "\n")
    (d / "summary.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if not k.startswith("pts_")} for r in rows], indent=1, default=float))
    print(f"\nwrote {d / 'summary.md'} and {d / 'summary.json'}")


if __name__ == "__main__":
    main()
