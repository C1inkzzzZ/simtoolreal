"""Compare training runs from their `[trajectory] step` lines, segment by segment (README section 33).

Training statistics come from the sampled (exploring) actions over blocks of every level in [0, L_max], so they read
worse than deterministic play and cannot be compared with play numbers; two runs trained the same way (v4.3 and its
control) can be compared with each other. The tracking errors, lost rate and successes do not depend on the reward
kernels; the reward per step does, so it is not shown.

    python finetune_velocity/tools/compare_training.py logs/traj_ft_24427510.out logs/traj_ft_24427511.out [segments]
"""
import re
import sys

FIELDS = [
    ("track", r"track succ ([\d.]+)"), ("lost", r"lost ([\d.]+)"), ("static", r"static succ ([\d.]+)"),
    ("d cm", r" d ([\d.]+) cm"), ("|dv| acc", r"\|dv\| ([\d.]+)/[\d.]+/[\d.]+ m/s"),
    ("|dv| std", r"\|dv\| [\d.]+/([\d.]+)/[\d.]+ m/s"), ("|dv| dec", r"\|dv\| [\d.]+/[\d.]+/([\d.]+) m/s"),
    ("hard track", r"hard: track ([\d.]+)"), ("hard lost", r"hard: track [\d.]+ lost ([\d.]+)"),
    ("hard dec |dv|", r"hard: track [\d.]+ lost [\d.]+ decel \|dv\| ([\d.]+)"),
    ("settle |dv|", r"settle share [\d.]+ \|dv\| ([\d.]+)"),
]


def segments(path, k):
    lines = [ln for ln in open(path, errors="ignore") if ln.startswith("[trajectory] step")]
    steps = [int(re.search(r"step (\d+)", ln).group(1)) for ln in lines]
    n = len(lines)
    out = []
    for i in range(k):
        seg = lines[i * n // k:(i + 1) * n // k]
        if not seg:
            continue
        row = {"steps": f"{steps[i * n // k]}-{steps[(i + 1) * n // k - 1]}", "n": len(seg)}
        for name, pat in FIELDS:
            v = [float(m.group(1)) for m in (re.search(pat, ln) for ln in seg) if m]
            row[name] = sum(v) / len(v) if v else float("nan")
        out.append(row)
    return n, out


def main():
    args = sys.argv[1:]
    k = int(args.pop()) if args and args[-1].isdigit() else 5
    for path in args:
        n, rows = segments(path, k)
        print(f"== {path}: {n} lines, {k} segments (control steps; 16 per epoch)")
        print("  " + " | ".join(["steps".rjust(13)] + [name.rjust(len(name) if len(name) > 6 else 6)
                                                       for name, _ in FIELDS]))
        for r in rows:
            print("  " + " | ".join([r["steps"].rjust(13)] + [f"{r[name]:.3f}".rjust(len(name) if len(name) > 6 else 6)
                                                              for name, _ in FIELDS]))


if __name__ == "__main__":
    main()
