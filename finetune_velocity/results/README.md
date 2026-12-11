# Evaluation results behind the report

The files the report's Isaac Gym tables and momentum figure were computed from, copied from the evaluation runs
(absolute cluster paths in the play logs replaced by repository-relative ones). Rebuild the tables and the figure
from them on any computer:

```bash
python finetune_velocity/scripts/make_figures.py
```

The files keep the run names used at the time: **`v41` is V5**, `ft_pretrained` and `released` are the released
SimToolReal policy, and `released (+2 cm)` is the released policy with its last goal 2 cm past the surface.

| Folder | Report | Contents | Made by |
|---|---|---|---|
| `strike_eval/` | Table VI, Fig. 7 | one JSON per policy, hammer and commanded speed (32 environments each, per-environment values included); `summary.md` / `summary.json`: the tables | `scripts/eval_strike.sh` (`force_eval/run_strike_eval.py`, `force_eval/summarize_strike_eval.py`) |
| `dextoolbench/` | Table VII | `ft_<policy>/<category>/<tool>/<task>/eval.json` (10 episodes per pair) and `summary.txt` per policy | `scripts/eval_dextoolbench.sh` (`run_dextoolbench_eval.py`) |
| `tracking/` | Table VIII | the four deterministic play logs (V4 and V5 at curriculum levels 0 and 1; job ids in the names) | `scripts/eval_tracking.sh` (`tools/summarize_play.py`) |
| `fig_strike_momentum.png` | Fig. 7 | the momentum figure as `make_figures.py` draws it | `scripts/make_figures.py` |

In Table VIII, *tracking success* is the share of moving steps on which both the keypoint distance and the velocity
error are within the level's tolerances (6 cm and 40% at level 0, 1 cm and 15% at level 1), *lost blocks* the share of
motion blocks abandoned after falling more than 15 cm behind the reference, and the decelerating speed error is the
mean |v - v_ref| on steps where the reference slows down (`summarize_play.py`: `track_succ`, `lost`, `d_cm`, the last
`|dv|` value, `static_succ`).
