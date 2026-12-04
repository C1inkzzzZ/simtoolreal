"""Force-task evaluation: tables and scores over all strike runs (README sections 29.3-29.4).

Reads every <dir>/*.json written by run_strike_eval.py (strike goals only). The project's question is whether velocity
information lets a policy strike: arrive at a commanded speed without slowing down, so that the impact (not pressing
afterwards) grows with the commanded speed v*. Reported per policy, hammer, fixture and v*:

- rates: reached the top pose, struck (first contact after the start), dropped the hammer after the start (and the
  median time from contact to the drop);
- the strike, from the hammer's motion (independent of the fixture and of any push after contact): contact speed v_c,
  its error |v_c - v*| / v*, the share of the approach's peak speed (last 5 cm) kept at contact ("kept": ~1 for a
  strike, small when the hammer is slowed down and placed), the hammer's momentum at contact m v_c;
- gauge: impact impulse (J100 minus what the steady push alone reads, strike_eval_lib.impact_push_split) and the
  push the arm keeps pressing with 100-200 ms after contact;
- nail (hold 20 N, above what the arms press with, so only an impact drives it): depth 100 ms and 0.5 s after contact.

Per policy: the slope of v_c on v* (1 = follows the command, 0 = ignores it), the median speed error and "kept", the
slope of the impact impulse / nail depth on v*, the spread of the impact impulse at one v* (coefficient of variation),
and the speed-accurate strike rate over all envs: struck, kept >= 0.8 of the approach speed, |v_c - v*| <= 15% v*
(and for the nail, the face within 1.2 cm of it, Leo's tolerance).

    python finetune_velocity/force_eval/summarize_strike_eval.py [evals/strike_eval]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SPEED_TOL = 0.15
KEPT_MIN = 0.8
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
    ok = (e.get("contact") and e.get("contact_speed") is not None and e.get("speed_kept") is not None
          and e["speed_kept"] >= KEPT_MIN and abs(e["contact_speed"] - v_star) <= SPEED_TOL * v_star)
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
            "imp": mean_sd(vals(strikes, "impact_impulse")), "push": med(vals(strikes, "push_force")),
            "J100": med(vals(strikes, "J100")),
            "d100": mean_sd(vals(strikes, "nail_depth_100")), "d500": med(vals(strikes, "nail_depth")),
            "driven": (np.mean([x > 1e-4 for x in vals(strikes, "nail_depth_100")])
                       if vals(strikes, "nail_depth_100") else float("nan")),
            "offset": med(vals(strikes, "face_offset_xy")),
            "good": np.mean([good_strike(e, v, s["fixture"]) for e in envs]),
            "pts_vc": [(v, x) for x in vc], "pts_kept": [x for x in vals(strikes, "speed_kept")],
            "pts_imp": [(v, x) for x in vals(strikes, "impact_impulse")],
            "pts_d": [(v, x) for x in vals(strikes, "nail_depth_100")],
        })

    holds = sorted({r["hold"] for r in rows if r["fixture"] == "nail"})
    lines = [f"# Strike evaluation summary ({len(runs)} runs from {d})", ""]
    sort = lambda r: (r["hammer"], r["policy"], r["v"])  # noqa: E731
    gauge = sorted([r for r in rows if r["fixture"] == "gauge"], key=sort)
    if gauge:
        lines += ["## Force gauge", "",
                  "| policy | hammer | v* | envs | top | strike | dropped | drop after contact (s) | v_c | \\|v_c−v*\\|/v* "
                  "| kept | m·v_c (N·s) | impact impulse (N·s) | push (N) | J100 (N·s) | speed-accurate strikes |",
                  "|" + "---|" * 16]
        for r in gauge:
            lines.append(
                f"| {r['policy']} | {r['hammer']} | {r['v']:.1f} | {r['n']} | {r['top']:.2f} | {r['strike']:.2f} | "
                f"{r['dropped']:.2f} | {r['drop_t']:.2f} | {r['vc']:.3f} | {r['verr']:.2f} | {r['kept']:.2f} | "
                f"{r['p']:.4f} | {r['imp'][0]:.4f} ± {r['imp'][1]:.4f} | {r['push']:.1f} | {r['J100']:.3f} | "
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
              "approach's peak speed still there at contact (1 = strike, small = placed). Impact / depth slope: how much "
              "the impact grows per m/s of commanded speed. CV: spread of the impact impulse at one v* (mean over v*).",
              "",
              "| policy | hammer | fixture | slope of v_c on v* | median \\|v_c−v*\\|/v* | median kept | strikes with kept ≥ 0.8 "
              "| impact or depth slope | impact CV | speed-accurate strikes (all envs) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["hammer"], r["fixture"])].append(r)
    for (pol, hammer, fixture), rs in sorted(agg.items()):
        pts = [p for r in rs for p in r["pts_vc"]]
        kept = [k for r in rs for k in r["pts_kept"]]
        if fixture == "gauge":
            sl = slope([p for r in rs for p in r["pts_imp"]])
            cvs = [r["imp"][1] / r["imp"][0] for r in rs if r["imp"][0] > 0]
            cv = f"{np.mean(cvs):.2f}" if cvs else "–"
            sl_s = f"{sl:.3f} N·s per m/s"
        else:
            sl = slope([p for r in rs for p in r["pts_d"]])
            cv, sl_s = "–", f"{1000 * sl:.1f} mm per m/s"
        n_env = sum(r["n"] for r in rs)
        good = sum(r["good"] * r["n"] for r in rs) / n_env
        lines.append(
            f"| {pol} | {hammer} | {fixture} | {slope(pts):.2f} | {med([abs(b - a) / a for a, b in pts]):.2f} | "
            f"{med(kept):.2f} | {np.mean([k >= KEPT_MIN for k in kept]) if kept else float('nan'):.2f} | {sl_s} | "
            f"{cv} | {good:.2f} |")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    (d / "summary.md").write_text(text + "\n")
    (d / "summary.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if not k.startswith("pts_")} for r in rows], indent=1, default=float))
    print(f"\nwrote {d / 'summary.md'} and {d / 'summary.json'}")


if __name__ == "__main__":
    main()
