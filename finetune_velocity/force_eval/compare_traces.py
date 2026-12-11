"""Compare two per-step traces of env 0 (trace_dtb.py and run_strike_eval.py --trace), devlog section 29.3.

    python finetune_velocity/force_eval/compare_traces.py <a.json> <b.json>
"""
import json
import sys

import numpy as np


def load(p):
    t = json.load(open(p))
    return {k: np.array(v) for k, v in t.items()}


def goal_steps(s):
    return [int(i) + 1 for i in np.where(np.diff(np.concatenate([[0], s])) > 0)[0]]


a, b = load(sys.argv[1]), load(sys.argv[2])
for name, t in (("A " + sys.argv[1], a), ("B " + sys.argv[2], b)):
    g = goal_steps(t["successes"])
    print(f"{name}: {len(t['successes'])} steps, {t['successes'].max() if len(t['successes']) else 0} goals, "
          f"goal steps {g[:12]}{' ...' if len(g) > 12 else ''}")
    print(f"   min keypoint distance before goal 1: "
          f"{t['kpd'][:g[0] if g else len(t['kpd'])].min():.4f}, object start {np.round(t['obj'][0], 3).tolist()}")
n = min(len(a["obs"]), len(b["obs"]))
print(f"\nobs size {a['obs'].shape[1]} vs {b['obs'].shape[1]}")
if a["obs"].shape[1] == b["obs"].shape[1]:
    d = np.abs(a["obs"][:n] - b["obs"][:n])
    for k in range(min(n, 6)):
        idx = np.where(d[k] > 1e-3)[0]
        print(f"obs step {k}: max diff {d[k].max():.4f}, {len(idx)} entries > 1e-3: "
              + ", ".join(f"[{i}] {a['obs'][k, i]:.4f} vs {b['obs'][k, i]:.4f}" for i in idx[:12]))
    first = np.where(d.max(axis=1) > 1e-3)[0]
    print(f"first obs step differing by > 1e-3: {int(first[0]) if len(first) else None} of {n}")
    if len(first):
        k = int(first[0])
        idx = np.argsort(-d[k])[:12]
        print(f"   there: " + ", ".join(f"[{i}] {a['obs'][k, i]:.4f} vs {b['obs'][k, i]:.4f}" for i in idx if d[k, i] > 1e-3))
m = min(len(a["act"]), len(b["act"]))
da = np.abs(a["act"][:m] - b["act"][:m]).max(axis=1)
print(f"action max diff, steps 0-5: {np.round(da[:6], 4).tolist()}; first > 1e-3: "
      f"{int(np.argmax(da > 1e-3)) if (da > 1e-3).any() else None}")
for k in (0, 30, 60, 120, 240):
    if k < min(len(a["obj"]), len(b["obj"])):
        print(f"step {k}: object z {a['obj'][k, 2]:.3f} vs {b['obj'][k, 2]:.3f}, keypoint dist {a['kpd'][k]:.4f} vs "
              f"{b['kpd'][k]:.4f}, goals {a['successes'][k]} vs {b['successes'][k]}")
