"""Diagnostic (README section 29.3): run dextoolbench/eval_isaacgym.py unchanged, recording what run_strike_eval.py
--trace records (env 0's obs, actions, success count, keypoint distance, progress, object pose per step), so the two
can be compared step by step with compare_traces.py.

    python finetune_velocity/force_eval/trace_dtb.py <trace.json> <eval_isaacgym.py arguments...>
"""
# isort: off
from isaacgym import gymapi  # noqa: F401
import torch  # noqa: F401
# isort: on

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dextoolbench.eval_isaacgym as E  # noqa: E402

OUT = sys.argv.pop(1)
trace = {"obs": [], "act": [], "successes": [], "kpd": [], "progress": [], "obj": [], "episode_starts": []}
_orig_step, _orig_reset, _orig_episode = E.EvalRunner._step, E.EvalRunner._reset, E.EvalRunner._run_episode


def _reset(self):
    obs = _orig_reset(self)
    trace["obs"].append(obs[0].tolist())  # the last of these before an episode is its first policy input
    return obs


def _step(self, action):
    obs, done = _orig_step(self, action)
    if len(trace["episode_starts"]):
        trace["act"].append(action[0].tolist())
        trace["obs"].append(obs[0].tolist())
        trace["successes"].append(int(self.env.successes[0]))
        trace["kpd"].append(float(self.env.keypoints_max_dist_fixed_size[0]))
        trace["progress"].append(int(self.env.progress_buf[0]))
        trace["obj"].append(self.env.object_state[0, :7].tolist())
    return obs, done


def _run_episode(self):
    if trace["episode_starts"]:  # one episode only
        return
    trace["obs"].clear()
    trace["episode_starts"].append(0)
    _orig_episode(self)


E.EvalRunner._step, E.EvalRunner._reset, E.EvalRunner._run_episode = _step, _reset, _run_episode
E.time.sleep = lambda *_: None  # no real-time pacing
try:
    E.main()
finally:
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(trace, f)
    print(f"[trace_dtb] {len(trace['successes'])} steps, {max(trace['successes'], default=0)} goals; wrote {OUT}")
