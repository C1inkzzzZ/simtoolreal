"""Average the `[trajectory] step` lines of deterministic play logs (devlog sections 25-28, 31).

Each line covers only ~20 blocks, so single lines are noisy; compare runs on these means.

    python finetune_velocity/tools/summarize_play.py 24330830 24330831          # job ids (logs/traj_play_<id>.out)
    python finetune_velocity/tools/summarize_play.py logs/traj_play_24330830.out  # or paths
"""
import os
import re
import sys

PAT = {
    "track_succ": r"track succ ([\d.]+)", "lost": r"lost ([\d.]+)", "d_cm": r" d ([\d.]+) cm",
    "omega": r"omega ([\d.]+)", "static_succ": r"static succ ([\d.]+)", "track_rew": r"track rew/step ([\d.]+)",
    "sat": r"sat ([\d.]+)", "cruise_slope": r"cruise slope ([-\d.]+)",
    # v4.2 lines (devlog section 31)
    "hard_dec_dv": r"decel \|dv\| ([\d.]+) m/s", "weighted": r"weighted share ([\d.]+)",
    "settle_dv": r"settle share [\d.]+ \|dv\| ([\d.]+)", "err_after_acc": r"speed err after accel ([-+\d.]+)",
    "err_after_dec": r"after decel ([-+\d.]+)", "change_blocks": r"blocks with speed changes ([\d.]+)",
}


def summarize(path: str) -> None:
    txt = open(path, errors="ignore").read()
    lines = [ln for ln in txt.splitlines() if "[trajectory] step" in ln]
    level = re.search(r"level ([\d.]+)", lines[0]).group(1) if lines else "?"
    print(f"== {path}: level {level}, {len(lines)} lines, {'OOM' if 'OutOfMemory' in txt else 'no OOM'}")
    if not lines:
        return
    for k, p in PAT.items():
        v = [float(m.group(1)) for m in (re.search(p, ln) for ln in lines) if m]
        if v:
            print(f"  {k:12s} {sum(v) / len(v):.3f}")
    b = [tuple(map(int, m.groups())) for m in (re.search(r"blocks (\d+) done (\d+) failed (\d+)", ln) for ln in lines) if m]
    s = [sum(x) for x in zip(*b)]
    print(f"  blocks started / done / failed {s}  failed {100 * s[2] / max(s[0], 1):.1f}%")
    dv = [tuple(map(float, m.groups())) for m in (re.search(r"\|dv\| ([\d.]+)/([\d.]+)/([\d.]+)", ln) for ln in lines) if m]
    print("  |dv| accel / steady / decel (m/s)", " / ".join(f"{sum(x) / len(x):.3f}" for x in zip(*dv)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for a in sys.argv[1:]:
        summarize(a if os.path.exists(a) else f"logs/traj_play_{a}.out")
