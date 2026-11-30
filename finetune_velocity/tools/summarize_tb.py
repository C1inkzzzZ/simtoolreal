"""Training curves of a timed-task run from TensorBoard, averaged over equal segments (README sections 26-28).

    python finetune_velocity/tools/summarize_tb.py 52_v41_a100            # run name under runs/
    python finetune_velocity/tools/summarize_tb.py 52_v41_a100 --segments 4
"""
import argparse
import glob

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

KEYS = [
    "traj/level/frame", "traj/block_level_mean/frame", "traj/lost_rate/frame", "traj/hard_lost_rate/frame",
    "traj/track_success/frame", "traj/hard_track_success/frame", "traj/hard_dec_dv/frame", "traj/phase_dec_dv/frame",
    "static/success_rate/frame", "traj/rew_track_per_moving_step/frame", "traj/arm_action_saturation_moving/frame",
    "traj/sched_braked/frame", "losses/bounds_loss", "info/last_lr",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--segments", type=int, default=8)
    args = ap.parse_args()
    f = sorted(glob.glob(f"runs/{args.run}/summaries/*tfevents*"))[-1]
    a = EventAccumulator(f, size_guidance={"scalars": 0})
    a.Reload()
    have = set(a.Tags()["scalars"])
    print(f"{args.run}: {len(a.Scalars('info/last_lr'))} epochs logged; mean of each of {args.segments} equal segments")
    for k in KEYS:
        if k not in have:
            print(f"  {k:42s} (not logged)")
            continue
        v = [e.value for e in a.Scalars(k)]
        n = len(v)
        seg = [v[i * n // args.segments:(i + 1) * n // args.segments] for i in range(args.segments)]
        print(f"  {k:42s} " + "  ".join(f"{sum(s) / len(s):.3g}" if s else "-" for s in seg))
