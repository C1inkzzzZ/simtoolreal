# 在官方 SimToolReal checkpoint 上加入速度目标做微调：第一次实验（v1）

本文档说明 `velocity-finetune` 分支里每一处改动是什么、为什么这样做，以及怎么在 Zaratan 上运行。
英文完整版见 `README.md`（给 Leo），两份内容一致。

研究问题：**在 pose 之外再给策略一个目标速度（pose + orientation + velocity goal），能否帮助需要力的工具任务？**
这一步只做训练端：在 Isaac Gym 里把官方模型微调成能"按指定速度经过指定位姿"的策略。

> **当前状态（分支 `trajectory-goals`）**：v1 和 v2（第 1–13 节）用的是"助跑点 + 击打点"的单次击打目标，后来发现它们的目标序列在动力学上不自洽（第 13 节）。所以现在的版本 **v3** 改成了平滑随机轨迹，每个路点都带速度：设计见第 14 节，环境实现见第 15 节，smoke 测试和修改见第 16 节，参数说明见第 17 节，起点模型的选择见第 18 节。**第 19 节汇总了 v3 正式训练的设置和评估计划；第 20 节是 v3 的结果；第 21–22 节是官方设置和确定性运行的结论；第 23 节是当前版本 v4（按时间推进的参考轨迹）；第 24 节是 smoke test 第 1 步；第 25 节是 bounds loss 修复和 v4 正式训练；第 26 节是它的结果；第 27 节是 v4.1，按时间推进的课程；第 28–30 节是它的结果、施力评估和 DexToolBench；第 31 节是 v4.2：按阶段加权、轨迹中间的速度变化和更小的手臂探索噪声；第 32 节是执行器极限测试和离线复查；第 33 节是 v4.3 及其对照运行（当前进度）。**


### 到目前为止尝试过的所有方案（细节见对应章节）

所有对比的基线都是**官方 SimToolReal 模型**。研究问题是：给目标加上速度后，模型在需要施加力的任务（例如锤钉子）上能否表现更好。这类任务需要急加速、急减速以及接触时的速度变化，而官方模型的训练里没有这些。

| 版本 | 尝试了什么 | 结果 | 章节 |
|---|---|---|---|
| v1 | 一半目标改成速度目标（先到助跑点，再以指定速度经过击打点）；速度输入用零权重扩展加入；从官方模型开始，A100，6000 个 epoch | 速度成功率 0.18 → 0.45，课程一直在 level 0；主要是方向误差（约 33°）；静止成功率 0.89 | 1–9 |
| v2 | 更密集的奖励，手臂更快（×1.95），从 v1 继续，3500 个 epoch | 速度成功率 0.45–0.48，level 0.10；DexToolBench 95.4%，官方 92.4%（没有遗忘） | 10–12、18 |
| 诊断 | 横向偏差从哪来？ | “助跑点 + 击打点”的目标序列在动力学上不自洽 → 改成平滑轨迹 | 13 |
| v3 | 平滑随机轨迹，每个路点都带速度；工具到达路点后目标才前进（按事件推进）；从 v2 开始，A100，3500 个 epoch | 卡在 level 0.05，路点成功率 0.45；没有用上速度输入（巡航斜率约 0）；工具抢跑（速度从目标的 1.0 倍升到 1.23 倍） | 14–20 |
| v3.1 | 3 步速度窗口、每步速度惩罚、预览后面的路点、goalLead / goalSlide 选项；MIG 试跑 | 没有学到；“抖动”假设基本不成立 | 20 |
| 复查 | 官方训练设置（论文、repo），确定性运行 | 每步域随机化造成了约一半的横向速度；手臂速度上限限制了速度；官方模型约 80% 的时间手臂动作饱和（“全开或全关”） | 21–22 |
| v3.2 | 关闭每步随机化，手臂 ×3.45；MIG 试跑 | 仍然抢跑：按事件推进时，越早到达，后面的奖励就来得越早 | 22–23 |
| v4 | 按时间推进的参考轨迹：目标跟着时钟走，每一步都奖励位置和速度的跟踪，预览 0.1/0.25/0.5 秒；加入急加速 / 急减速段 | 未训练时的确定性运行：跟踪误差约 1.2 cm，没有延迟，不抢跑，巡航斜率约 1；手臂 ×6 比 ×3.45 差 | 23–24 |
| v4 + bounds | 用官方的 bounds loss 训练时，手臂动作均值漂到约 ±4，250 个 epoch 内模型就变差；改用 `bounds_loss_coef=0.01` | 不再变差；手臂不再“全开或全关”（饱和率 0.71 → 0.28）；1 小时的试跑太小，看不出有没有学到。**正在进行：** A100 正式训练 + 8 小时 MIG 长试跑（提前预警） | 25 |
| v4 正式训练 | 从 v3 开始，A100 3500 个 epoch，带 bounds 修复 | level 0：学会了平稳的速度控制（跟踪成功率 0.80，手臂饱和率 0.075）；level 1 几乎没进步：课程从未离开 level 0，训练中没有急变段 | 26 |
| v4.1 | 按时间推进的课程：L_max 按时间上升并带丢失率刹车，每条轨迹在 [0, L_max] 内单独抽取难度；从训练 48 开始，A100 | level 0 保持；level 1 略好（丢失率 0.39 → 0.37，d 3.04 → 2.71 cm）；减速段误差没变（0.14 m/s）；训练速度减半 | 27–28 |
| 施力评估 | 在 Isaac Gym 里评估官方模型、v4、v4.1 的施力任务：锤子以指令速度 v\*（0.2–0.4 m/s）敲测力台（弹簧阻尼平板）或钉子 | 第三次运行（29.6）：v4.1 能按指令速度敲 mallet（斜率 0.95，误差 10%，接触动量 0.08 → 0.15 N·s），v4 用 claw 时也能（斜率 0.74，误差 6%），但用 mallet 时在约 0.29 m/s 饱和；官方模型无论指令多少都以约 0.1 m/s（claw 约 0.04）把锤子放上去。按时间推进的模型落点离目标 1.6–1.9 cm（官方 0.4–0.7 cm）。在这个速度下，测力装置的读数主要来自接触后的按压 | 29–29.6 |
| DexToolBench v4 / v4.1 | 24 组 × 每组 10 个回合，静止位姿目标，同第 18 节 | v4 95.7%、v4.1 96.4%（官方 92.4%、v2 95.4%）：没有退化；只有锅铲类较弱（v4.1 flat_spatula serve_plate 18.8%） | 30 |
| v4.2 | 从 v4.1 开始：加速 / 减速步及其后 0.15 秒的跟踪奖励乘 5；大多数轨迹中间加入 1–4 次速度变化（慢档 / 快档、走走停停）；手臂探索噪声 σ 1.3 → 0.5；难度网格 0.25 以提高训练速度 | 试跑（2000 个 epoch）：level 1 减速段 \|dv\| 0.139 → 0.130 m/s（目标 ≤ 0.10）；在自己的轨迹上丢失率 0.28 → 0.36。逐项排除：减速的改善来自按阶段加权；不管去掉哪一项都丢失稳健性。对照运行暂缓 | 31–31.2 |
| 执行器极限测试 | v4.1 在 level 1 上，运动时手臂改由知道参考轨迹的脚本控制器驱动（16 种设置）：任何手臂指令能否比 0.139 m/s 停得好得多？ | 作业 13：脚本手臂连匀速都跟不好（无结论）。离线复查：手臂在 level 1 上能跟得好得多（下限约 0.01 m/s，策略 0.14）；level 1 的奖励核（σ 退火到成功阈值）在策略误差范围内是平的；速度比较有半步时间错位 | 32–32.1 |
| v4.3 | 从 v4.1 开始：宽核 + 窄核的跟踪奖励（宽核那一半在 level 1 上继续奖励改进）、阶段加权 5 倍、时间修正；和对照运行比较（v4.1 继续训练同样久，只加时间修正） | v4.3 在 level 1 上不比对照组好；对照组（v4.1 全难度继续训练）跟踪更好（减速 \|dv\| 0.147 → 0.117），但两者都失去了按速度击打的能力（斜率 ≈ 0）。**最终模型：v4.1** | 33–33.2 |

暂缓的工作：Leo 的 sweep 任务；只用位姿的对照训练（只有 v4 在施力任务上胜过官方模型时才做）；更高的最高速度。


### 交接：当前进度和如何继续（请先读这一节）

**东西在哪。** 在 Zaratan 上：`cd ~/scratch.cmsc848x/simtoolreal && source .venv/bin/activate`；分支 `trajectory-goals`（提交作业前先 `git pull`）。代码和文档都在 repo 里；模型和日志只在 Zaratan 上（`runs/`、`logs/`，不在 git 里）。

**模型**（每个版本都从上一个版本的模型开始，只有 v1 是从官方模型开始）：

| 版本 | 模型文件 | 是什么 |
|---|---|---|
| v1 | `runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth` | 速度目标（助跑点 + 击打点），第 1–9 节 |
| v2 | `runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth` | 更密集的奖励、更快的手臂；DexToolBench 95.4%（第 18 节） |
| v3 | `runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth` | 按事件推进的平滑轨迹（第 14–20 节） |
| v4 | `runs/48_timed_a100_bounds/nn/last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth` | 按时间推进的参考轨迹 + bounds 修复；只训练了 level 0（第 23–26 节） |
| **v4.1（最新）** | `runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth` | 按时间推进的课程 + 每条轨迹单独抽取难度（第 27–28 节） |

`runs/<name>/nn/<name>.pth`（没有 `last_` 前缀）是 rl_games 按“奖励最高”存的模型；任务变难后奖励会下降，所以它是训练早期的模型。请用 `last_<name>_ep_<N>_...` 这些文件。

**现在的进度**（第 28 节）：v4.1 能很好地跟踪平滑的参考轨迹（level 0：跟踪成功率 0.80，d 1.3 cm，静止成功率 0.96），在 level 1 上也有小幅进步（丢失率 0.39 → 0.37，d 3.0 → 2.7 cm）。但 level 1 的减速段速度误差（0.14 m/s，是匀速段的两倍）在所有版本里都没有改善，而急减速正是项目需要的能力。所有对比的基线都是官方 SimToolReal 模型。施力任务评估（锤子以指定速度敲测力台 / 钉子，测冲量、接触速度和钉子深度）已经搭好，各部分分别验证过（第 29–29.3 节）；第一次完整评估是作业 11（第 29.3 节）。

**现在（第 31–31.1 节）：** v4.2 同时采用了下面四个方向。MIG 试跑只把减速误差改善了一点（0.139 → 0.130 m/s），稳健性还变差了；下一步是三个逐项排除的作业（每次去掉一项）。下面是第 28 节之后写下的方向：
1. 按阶段给跟踪奖励加权：减速步只占运动步的约 3%，所以只占约 3% 的奖励。提高加速 / 减速步的权重（比如让它们占约 25%）。改动小，能直接检验这个假设。
2. 让每条轨迹里有更多速度变化（走走停停、多个巡航速度），让减速步变多。需要改轨迹生成器。
3. 降低手臂的探索噪声 σ（≈ 1.3，比动作范围还宽；训练中从未变化）。
4. 训练速度：v4.1 的训练速度只有 v4 的一半（按难度分组调用采样器，第 28 节），所以 3500 个 epoch 的 A100 训练 8 小时跑不完（只跑了 2785 个）。不管选哪个方向都需要。

**运行之前要知道的：**
- v4 之后的每次训练都在 `EXTRA` 里传 `train.params.config.bounds_loss_coef=0.01`（它不在配置文件里），并设 `NODR=1`（关闭每步随机化）。没有 bounds 修复，模型训练 250 个 epoch 就会变差（第 25 节）。
- 启动大约要 15 分钟，日志里才会出现 `override` 那几行；先确认它们，再等结果。
- 训练统计用的是随机采样的动作（σ ≈ 1.3），看起来比模型实际水平差很多（level 0：约 0.2 对 0.80）。判断一个模型要看确定性运行。
- 1 小时的 MIG 试跑（约 2500 万帧）只能看出有没有东西坏掉，看不出模型有没有学到（第 25 节）。
- 作业怎么结束的，用 `sacct -j <id> --format=JobID,JobName%15,State,Elapsed,ExitCode -X` 查。

**命令**（作业日志在 `logs/`；把 `<...>` 换成实际值）：
```bash
CK=runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth
# 从最新模型开始的 1 小时 MIG smoke test
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,EPOCHS=2000,EXTRA="train.params.config.bounds_loss_coef=0.01 <其他覆盖项>" \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# A100 训练（24576 个环境，最多 3500 个 epoch，8 小时上限）
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
grep -E "^override|SCHEDULED" logs/traj_ft_<job id>.out        # 约 15 分钟后（试跑的日志是 logs/traj_pilot_<job id>.out）
# level 1 和 level 0 的确定性运行（各 25 分钟，384 个环境）
for L in 1.0 0.0; do sbatch --export=ALL,NAME=<name>_L${L},CKPT=<checkpoint>,NODR=1,LEVEL=${L} finetune_velocity/slurm/8_play_traj_mig.sbatch; done
python finetune_velocity/tools/summarize_play.py <job id 1> <job id 2>   # 确定性运行日志的平均值
python finetune_velocity/tools/summarize_tb.py <run name>                # 训练曲线，分 8 段
python finetune_velocity/tests/test_trajectories.py                      # CPU 测试（20 个）
# v4.2 试跑：测试、从 v4.1 训练 2000 个 epoch、在 level 1 上和 v4.1 对比（第 31 节）
sbatch --export=ALL,NAME=60_v42_pilot finetune_velocity/slurm/12_pilot_v42_mig.sbatch
# v4.2 A100 训练
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v42.yaml,ARMSIGMA=0.5,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
```

---

## 1. 总体思路

1. 不从头训练，而是从官方发布的 checkpoint（DexToolBench 基线总成功率 93.3%）继续训练，只改速度目标必需的部分。
   这样策略原有的抓取、搬运和姿态跟踪能力可以直接复用。
2. 一半目标保持官方的静态目标（官方规则完全不变），另一半换成速度目标。静态目标的作用是防止遗忘：
   微调后的策略仍应能完成 DexToolBench。
3. 速度相关的设计尽量照搬 Leo 在 MuJoCo 里已经验证过的设置（pose-velocity：plate 76% / nail 96% / sweep 58%）。
   只有在 SimToolReal 的结构要求不同的地方才改动，这些地方都在下文写明了原因。
4. 新增的观测通过"零权重扩展"接入网络：微调开始时，策略和 critic 的输出与官方模型逐位相同，然后才慢慢学会使用速度信息。

---

## 2. 文件清单

| 文件 | 内容 |
|---|---|
| `isaacgymenvs/tasks/simtoolreal/velocity_env.py` | 新任务 `SimToolRealVelocity`（继承官方 `SimToolReal`），包含目标、奖励、观测、臂速、课程和日志 |
| `isaacgymenvs/tasks/simtoolreal/velocity_goals.py` | 纯 torch 函数，不依赖 Isaac Gym，可以在 CPU 上测试：锥内采样、速度目标采样、速度匹配、课程 |
| `isaacgymenvs/tasks/simtoolreal/env.py` | 只加了 2 个空钩子（`_extra_obs_type_sizes`、`_add_extra_obs`），官方行为不变 |
| `isaacgymenvs/tasks/__init__.py` | 注册 `SimToolRealVelocity` |
| `finetune_velocity/velocity.yaml` | 速度目标的全部参数（命令行可覆盖） |
| `finetune_velocity/expand_checkpoint.py` | 零权重扩展 checkpoint，并校验原有权重未变、新增列全为 0 |
| `finetune_velocity/launch_from_pretrained.py` | 启动脚本：`--task static`（原 sanity）或 `--task velocity`；自动扩展权重、critic 预热、严格加载 critic |
| `finetune_velocity/slurm/*.sbatch` | 零初始化检查（MIG）、冒烟测试（MIG）、v1 正式训练（A100）、v2 正式训练（A100，第 11 节） |
| `finetune_velocity/tests/test_cpu.py` | CPU 单元测试，包括"扩展后输出完全不变"的数值检查 |
| `dextoolbench/eval_isaacgym.py` | 关闭相机传感器（计算节点没有图形设备）；新增 `--extra-overrides` 参数 |

---

## 3. 改动与理由

### 3.1 目标类型：50% 静态 + 50% 速度

每次换目标（每个 episode 的第一个目标，即抓起工具那一步，除外）时，以 `velocityGoalProb = 0.5` 的概率生成速度目标，否则生成官方静态目标。

- **静态目标（v_g = 0）**：完全沿用官方规则。keypoint 距离 ≤ `successTolerance × keypointScale` = 0.01 × 1.5 = 1.5 cm，累计 10 步算成功，每个"在目标附近"的步给 1000/10 = 100 奖励。
  - 理由：这就是官方 checkpoint 的训练目标。保持不变，就不会破坏它已学会的能力，DexToolBench 的结果也能和基线直接比较。
- **速度目标**：分两段，先 **lead-in**，再 **strike**（见 3.2）。
  - 理由（为什么是 50%）：速度目标需要足够多的样本才能学会；静态目标的比例又要足够高才能防止遗忘。先从 1:1 开始，如果静态成功率明显下降再调整。
- **第一个目标保持静态**（`velocityOnFirstGoal: False`）：第一个目标包含从桌上抓起工具。这一步本身就难，不宜再叠加速度要求。

### 3.2 速度目标的几何（strike + lead-in）

1. **strike 位姿**：先用官方的 delta 采样得到一个普通目标（相对上一个目标平移 ≤ 10 cm、旋转 ≤ 90°，并夹在官方 target volume 内）。
   - 理由：和官方目标的分布一致，策略熟悉这种位姿变化。
2. **方向 d**：在工具头 face 轴的锥内均匀采样，锥角由课程控制，从 30° 放宽到 180°（Leo 的 `vel_cone_deg`）。
   - 30° 相当于"用工具头的打击面去打"。180° 时方向任意，相当于扫、刮。
3. **25% 的陡峭下击**（d_z ≤ −0.85，Leo 的 `down_frac` / `down_max_z`）：先采样向下的方向，再把工具转一个最小角度，使头部轴落在 d 的锥内。
   - 理由：在随机姿态下，头部轴几乎不会朝下；不强制加入的话，钉钉子这类下击动作在训练中极少出现。Leo 的实验里也是这样处理的。
4. **lead-in 点**：位于 strike 位姿后方 12 cm（沿 −d），姿态与 strike 相同。keypoint 距离 ≤ 3 cm 即算到达，不需要停留，也没有 bonus（keypoint 进步奖励照常给）。到达后目标切换为 strike。
   - 理由：策略需要一段助跑才能在到达 strike 位姿时达到目标速度。没有 lead-in 时，最近的路线常常是从侧面绕过去，速度方向不对。之所以不要求停留，是为了让策略可以带着速度直接冲过 lead-in。
5. **可行性检查**：strike 点的工具原点必须在官方 target volume 内；lead-in 和 follow-through（strike 前方 8 cm）两个点允许超出 target volume 最多 `volumeMargin = 10 cm`。三个点的工具头中心都必须高于 `minHeadZ = 0.58 m`（桌面约 0.53 m）。10 cm 的余量是冒烟测试后加的，见第 8 节。每个目标试 8 个候选，取第一个可行的；8 个都不可行时退回静态目标。
   - 理由：保证击打前有助跑空间、击打后有穿出空间，工具头也不会被要求穿过桌面。日志里的 `vel/infeasible_frac` 记录退回比例。
6. **速度大小**：服从 U(speedLo, speedHi)，由课程从 0.15–0.35 m/s 逐步增加到 Leo 的 0.3–0.6 m/s。起点原本是 0.05–0.15 m/s，冒烟测试后提高了，见第 8 节。

**各工具类型的头部"打击面"轴**（工具坐标系：原点在手柄中心，+x 从手柄指向头部），见 `velocity_env.DEFAULT_HEAD_AXIS`，可在 yaml 的 `headAxis` 中修改：

| 类型 | 轴 | 双面 | 理由 |
|---|---|---|---|
| hammer | +y | 是 | 锤头在 y 方向较长，两端各有一个打击面 |
| screwdriver / marker | +x | 否 | 尖端沿手柄方向 |
| spatula | +x | 否 | 铲面沿 +x 推出 |
| eraser / brush | +z | 是 | 大平面的法向（橡皮擦和刷子用的是平面） |

这一项是我根据几何形状做的判断，不是官方定义。由于锥角最终会放宽到 180°，它只影响课程早期的方向分布。

### 3.3 尝试（attempt）判定：keypoint 距离 ≤ eps_kp（6 cm → 3 cm）

在 strike 阶段，第一个满足 keypoint 距离 ≤ `epsKp` 的步就是"尝试"。这一步只结算一次速度奖励，然后换下一个目标。

- 阈值直接与官方 fixed-size keypoint 距离（`keypoints_max_dist_fixed_size`）比较，**不再乘 keypointScale 1.5**。
  - 理由：官方用 `success_tolerance × 1.5` 是因为它的 tolerance 定义在缩放之前。Leo 的 `eps_kp` 本身就是直接比较的距离（6→3 cm），如果再乘 1.5 会变成 9→4.5 cm，与他的设置不一致。
- 为什么起点是 6 cm 而不是官方课程起点的 11 cm：Leo 发现阈值太大时，attempt 会在工具头还在 lead-in 附近对齐时就提前触发（oracle 在 0.11 时只有 42% 成功，0.06 时 94%）。
- 静态目标仍用 1.5 cm、10 步停留的官方规则，不受影响。

### 3.4 速度奖励：`1000 × exp(−|v_head − v_g| / (σ |v_g|))`，只在 attempt 时给一次

- 公式与 Leo 代码（`rewards.velocity_match`）一致，误差是**线性**的。**中期报告里写成平方是笔误，需要更正。**
- σ（`sigmaFrac`）由课程从 1.0 收紧到 0.25（Leo 的最终值）。
  - 理由：开始时策略几乎不会主动控制速度。σ 小的话，奖励接近 0，没有梯度信号。σ = 1 时，速度误差等于目标速度也还能拿到 37%。
- 除以 |v_g| 是相对误差，这样快目标和慢目标难度相近。
- **速度成功**（用于课程和日志，不影响奖励）：attempt 且 |dv| < epsVFrac × |v_g|，epsVFrac 从 0.6 收紧到 0.25（Leo 的 `eps_v_frac`）。

### 3.5 速度在工具头中心测量；keypoint 保持官方的手柄中心

- **keypoint 不改**：官方的 4 个 keypoint 以手柄中心为中心，并且它们本身就是策略的输入（`keypoints_rel_goal`、`keypoints_rel_palm`）。改成 Leo 的以头部为中心，会改变已有输入的含义，等于抛弃预训练权重。
- **速度在头部中心测**：击打效果取决于头部的速度，而不是手柄中心的速度。工具旋转时两者差别很大（v_head = v_obj + ω × r_head）。
  - 头部偏移 r_head = (handle_len/2 + head_len_x/2, 0, 0)，在生成工具时从 URDF 中读回（官方生成器不返回头部尺寸）。没有头部的 eraser 取手柄中心。
  - **测量方式**：用头部位置在一个控制步（1/60 s）内的有限差分计算速度，而不是根状态速度。理由是 PhysX 的根线速度可能是质心速度而不是原点速度（工具质心偏向头部），有限差分则不依赖这个约定。刚 reset 的那一步没有上一时刻位置，改用解析估计 v_obj + ω × R r_head。
- **副作用**：attempt 由手柄中心的 keypoint 判定，速度却在头部测量。keypoint 距离 ≤ 3 cm 时，姿态误差约 ≤ 16°，头部位置误差约在几厘米内。日志 `vel/head_err_at_attempt` 记录每次 attempt 时头部的实际位置误差；如果偏大，后续可以给 attempt 加一个头部误差条件。

### 3.6 臂速：为什么要提速，为什么不用官方的 tyler curriculum

- 官方每步关节目标的变化为 `armMovingAverage × dofSpeedScale × dt × a` = 0.1 × 1.5 / 60 = 0.0025 rad，即动作满幅时只有约 **0.15 rad/s**，远达不到 0.3–0.6 m/s 的击打速度。（代码里 `hand_dof_speed_scale` 这个名字虽然带 hand，实际作用于手臂的 7 个关节。）
- 做法：课程把这个速度乘以 `armSpeedMult`，从 1.5 倍增加到 6 倍（约 0.9 rad/s）。静态目标也使用同样的臂速，因为策略只有一个。
- 为什么不直接用官方的 tyler curriculum（`dofSpeedScaleFinal` 等）：
  1. 它按"每 episode 50 个目标的平均成功比例 > 0.6"升级，与速度表现无关；
  2. 它按墙钟时间（分钟）限制升级频率，MIG 和 A100 的速度不同，结果就会不同；
  3. 它同时控制若干"逐渐关闭观测"的开关，混在一起不好分析。
  所以改用下面这个只看速度表现的课程（官方 tyler 课程保持原样）。
- 课程开始时的臂速需要在冒烟测试中确认：看 `vel/speed_ratio`（|v_head|/|v_g|）。如果 level 0 时它远小于 1，说明手臂太慢，应提高 `armSpeedMult` 的起点。

### 3.7 课程：一个 level 同时控制所有速度参数

level ∈ [0, 1] 同时线性插值 σ、epsVFrac、epsKp、锥角、速度范围、臂速倍数（与 Leo 的 `CurriculumCfg` 相同）。

- 按"块"决策：每累计 `minSamples = 2048` 个结束的速度目标，看这一块的速度成功率。≥ 0.5 升一级（+0.05），< 0.2 降一级（阈值来自 Leo），其余不变；然后清空计数，开始下一块。
- **静态保护**：只有静态目标的成功率 ≥ 0.5 时才允许升级，避免为了速度牺牲原有能力。
- 两次变化之间至少间隔 160 个控制步（约 10 个 PPO epoch），给策略适应时间。
- level 保存在 checkpoint 的 env state 中，`--load-mode resume` 时会恢复；评估时用 `curriculum.fixedLevel` 固定。

### 3.8 新观测：v_g、v_head、v_head − v_g（9 维，除以 0.5 m/s）

- 追加在原 140 维之后，策略和 critic 都能看到（critic 的 162 维状态之后同样追加）。
- **v_head − v_g** 本可以由前两项算出，但直接给出误差能让网络更快学会修正。
- **lead-in 阶段也给出 strike 的 v_g**：让策略提前加速，这正是 lead-in 的目的。
- **手动缩放 0.5 m/s**：官方的输入归一化器（RunningMeanStd）已累计了海量样本（count 非常大），新维度的均值和方差几乎不会再被更新，会一直停留在初始值（0, 1）。因此需要手动把数值缩放到 1 左右（0.6 m/s → 1.2）。
- **不另加噪声**（"干净值"），但整个观测向量仍然经过官方的随机延迟队列（观测延迟这项 DR 保留）。
- **偏离原计划的一处**：critic 额外得到 2 维 `velocity_phase`（lead-in / strike 的 one-hot），策略没有。
  - 理由：lead-in 和 strike 的价值相差一个 0–1000 的 bonus，critic 如果分不清当前处于哪个阶段，价值估计会更噪。策略不需要这个信息：两个阶段的动作都是"朝目标按 v_g 运动"。这只影响 critic 的输入，同样是零初始化。

### 3.9 零权重扩展 checkpoint

- 网络输入的结构：actor 的 LSTM 读取 [obs 140 | SAPG 参数 32]，critic 的 MLP 读取 [state 162 | SAPG 参数 32]。rl_games 会在 env 观测后附加 block id，网络再把它替换为该 block 学到的 32 维向量。
- 因此新维度在第一层权重中的位置是第 140（critic 为 162）列，在 32 列 SAPG 参数**之前**。脚本在这里插入全零列，并把归一化器的新维度设为均值 0、方差 1。
- 结果：无论新输入是什么，第一层的预激活都不变，所以输出与官方模型完全相同（`tests/test_cpu.py` 用模拟的 LSTM 和 MLP 做了数值验证，`1_zero_init_check` 在真实环境中验证）。
- rl_games 的 weights 模式在 critic 形状不匹配时会静默跳过加载，这会掩盖扩展错误。启动脚本改为严格加载：不匹配就直接报错。
- 只保留权重（丢弃优化器状态等），只能用 `--load-mode weights` 加载。

### 3.10 critic 预热：前 20 个 epoch 只训练 critic

- 新任务的回报分布不同（多了一次性的速度 bonus），旧 critic 的价值估计会偏。如果一开始就更新策略，偏差大的 advantage 可能先把预训练策略带偏。
- 实现：前 20 个 epoch 把 actor 的学习率设为 0（critic 有自己的优化器，正常训练）。
  - 注意：adaptive 学习率调度在 KL = 0 时会不断调高学习率，所以每个预热 epoch 之后都把它重置为基础学习率，避免预热结束时出现一个超大的学习率。

### 3.11 其余保持官方设置的部分

- 域随机化、动作和观测延迟、物体状态噪声全部保持官方设置。注意官方 DR 包括对物体的随机速度冲量，偶尔会干扰某次 attempt，这是有意保留的。
- `successTolerance` 固定为 0.01。原因：官方配置从 0.075 开始课程，checkpoint 训练到的 0.01 保存在 env state 里，weights 模式不会恢复。sanity 实验已经验证过这一点。
- 每个目标的计时器（600 步）在到达 lead-in 时也会重置，所以 strike 阶段有完整的时间。
- `successes` 计数 = 静态成功数 + strike attempt 数（即"到达过的目标数"），沿用官方"每 episode 最多 50 个目标"的语义。速度质量另行统计。

### 3.12 训练超参数

| 项 | 值 | 理由 |
|---|---|---|
| 环境数 | 12288（6 个 SAPG block × 2048） | block 数由 checkpoint 固定为 6；6144 个环境实测约 12 GB 显存，12288 个在 40 GB 的 A100 上留有余量 |
| actor 学习率 | 5e-5（官方 1e-4） | 微调时步子小一点，减少遗忘 |
| critic 预热 | 20 epoch | 见 3.10 |
| 加载模式 | weights | 新优化器，epoch 从 0 开始 |

---

## 4. 与 Leo 的 pose-velocity 实现的对照

| 项 | Leo（MuJoCo） | 本实现（Isaac Gym 微调） | 原因 |
|---|---|---|---|
| keypoint 中心 | 工具头 | 手柄中心（官方） | keypoint 是预训练策略的输入 |
| 速度测量点 | 工具头 | 工具头（有限差分） | 一致 |
| 奖励 | 1000·exp(−\|dv\|/(σ\|v_g\|))，σ = 0.25 | 同一公式，σ 由 1.0 → 0.25 | 从预训练开始，先给宽松信号 |
| attempt 阈值 | eps_kp 6 → 3 cm | 同 | — |
| attempt 之后 | episode 结束 | 换下一个目标（episode 继续） | 官方是多目标 episode |
| 静态目标 | 另一个基线 | 50% 混合在同一个训练里 | 防止遗忘 |
| lead-in | 可达性检查点 | 显式的中间目标（12 cm，不停留） | 官方策略只会"到达位姿"，需要一个先到的点 |
| 训练方式 | BC（DAgger）+ PPO | 只用 PPO 从官方权重开始 | 已经有一个会操作的策略 |
| 动作 | head twist / 关节 | 官方关节目标 + 臂速倍数 | 不改动作空间 |

---

## 5. 在 Zaratan 上运行

```bash
cd ~/scratch.cmsc848x/simtoolreal
# 0. 还原之前手动改过的文件，把未跟踪的旧启动脚本移开，然后切换到新分支
git checkout -- dextoolbench/eval_isaacgym.py
mv finetune_velocity/launch_from_pretrained.py ~/launch_from_pretrained.old.py
git fetch origin && git checkout velocity-finetune

# 1. CPU 测试（登录节点即可）
source .venv/bin/activate
python finetune_velocity/tests/test_cpu.py

# 2. 零初始化检查（MIG，约 30 分钟）
sbatch finetune_velocity/slurm/1_zero_init_check_mig.sbatch
# 3. 冒烟测试（MIG）
sbatch finetune_velocity/slurm/2_smoke_mig.sbatch
# 4. 1、2 都正常后再提交正式训练（整块 A100，需要排队）
sbatch finetune_velocity/slurm/3_train_a100.sbatch
```

第一次运行时会自动生成 `pretrained_policy/model_velocity_obs149.pth`（扩展后的权重），以后直接复用。

**判断标准**

- 零初始化检查：日志中 `success_ratio`、`successes` 应与 `00_ft_sanity_tol1` 相近（同为 768 个环境）。如果明显更差，说明扩展或观测接入有问题，不要继续。
- 冒烟测试：每 80 步出现一行 `[velocity] ...`；`infeasible` 大约 < 0.3；`attempts` > 0；没有 NaN，没有崩溃；记下 fps。
- 正式训练：重点看 `vel/level` 是否上升、`vel/success_rate`、`static/success_rate`（不应明显下降）、`vel/speed_ratio`（应接近 1）、`vel/head_err_at_attempt`。

**用 DexToolBench 评估微调后的策略**（静态任务；固定的目标轨迹会自动关闭速度目标）：

```bash
python dextoolbench/eval_isaacgym.py ... --config-path runs/20_vel_ft_v1/config.yaml \
    --checkpoint-path runs/20_vel_ft_v1/nn/<ckpt>.pth \
    --extra-overrides task.env.velocity.curriculum.fixedLevel=<训练结束时的 vel/level>
```

`fixedLevel` 决定臂速倍数，必须与训练结束时的 level 一致，否则策略会在另一个臂速下运行。

一次跑完全部 24 个物体/任务组合（每个 10 个 episode，和官方 `run_all_evals_isaacgym.py` 的协议相同），并生成汇总 `evals/ft_<名字>/summary.txt`：

```bash
sbatch --export=ALL,NAME=v2,CFG=runs/31_vel_ft_v2/config.yaml,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth,LEVEL=0.10 \
    finetune_velocity/slurm/5_eval_dextoolbench_mig.sbatch
python finetune_velocity/run_dextoolbench_eval.py --summarize evals/ft_v2 evals/ft_pretrained   # 对比
```

---

## 6. 日志指标（TensorBoard：`runs/<name>/summaries`）

| 指标 | 含义 |
|---|---|
| `vel/level` 及 `vel/sigma_frac`、`eps_kp`、`cone_deg`、`speed_hi`、`arm_speed_mult` | 当前课程等级及对应参数 |
| `vel/success_rate` | 速度成功数 / 结束的速度目标数（课程依据） |
| `vel/attempt_rate` | 有 attempt 的速度目标比例（另一部分在 lead-in 或 strike 途中 episode 就结束了） |
| `vel/q_v`、`vel/dv_rel`、`vel/speed_ratio`、`vel/cos_dir` | attempt 时的速度匹配度、相对误差、速度大小比、方向余弦 |
| `vel/head_err_at_attempt`、`vel/kp_dist_at_attempt` | attempt 时工具头位置误差、keypoint 距离 |
| `vel/infeasible_frac` | 因不可行而退回静态目标的比例 |
| `vel/down_frac_of_attempts`、`vel/down_success_given_attempt` | 下击在 attempt 中的占比及其成功率 |
| `static/success_rate` | 静态目标成功率（防遗忘的主要指标） |
| `kp_rew/*`、`bonus/*` | 按目标类型拆分的 keypoint 奖励和 bonus |
| `successes`、`success_ratio` | 官方指标（每个 episode 到达的目标数） |

---

## 7. 已知风险和待验证项

1. **level 0 时手臂是否足够快**：看冒烟测试中的 `vel/speed_ratio`。
2. **下击的可行比例**：工具头朝下时，可行性检查更容易失败，实际下击占比可能低于 25%（`vel/down_frac_of_attempts`）。
3. **头部轴的选择**（尤其是 brush、eraser）只是我的判断，可以在 yaml 里修改。
4. **观测延迟**：官方对整个观测向量做随机延迟（最多几步）。这会让 v_head 滞后，可能限制速度精度。如有需要，可以对速度项单独关闭延迟，作为消融实验。
5. **attempt 与头部位置不完全一致**（见 3.5）：通过 `vel/head_err_at_attempt` 观察。
6. **速度任务评估**（plate / nail / sweep）尚未移植到 Isaac Gym，是下一步的工作。在那之前，训练日志中的 `vel/*` 是主要证据。

---

## 8. 冒烟测试（v1）的结果和随后的调整

**零初始化检查**（`10_vel_zero_init`，768 个环境，60 epoch，actor 冻结，关闭速度目标，臂速 ×1）：

| | 扩展后的模型 | 官方模型（`00_ft_sanity_tol1`，同一时间点） |
|---|---|---|
| successes | 0.875 | 0.914 |
| true_objective_mean | 8.10 | 7.48 |
| 静态目标成功率 | 0.887 | — |

两者在随机波动范围内一致，说明零权重扩展是正确的。另外，critic 是严格加载的，能跑完本身就说明形状完全匹配。

**冒烟测试**（`11_vel_smoke`，768 个环境，150 epoch，前 20 个只训练 critic）：完整流程跑通，没有崩溃，也没有 NaN。

| 指标 | 观察到的值 | 解读 |
|---|---|---|
| 静态目标成功率 | 0.86–0.95 | 与零初始化时相近，引入速度目标没有破坏原有能力 |
| attempt_rate | 0.84–1.0 | 速度目标几乎都能到达 strike 位姿 |
| head_err_at_attempt | 4.5–5 cm | attempt 时工具头位置误差在 6 cm 阈值内 |
| 下击占比 | 0.28 | 接近设计的 25% |
| **infeasible_frac** | **0.42–0.69** | 一半以上的速度目标退回成了静态目标，花在速度目标上的步数只有约 17% |
| **speed_ratio** | **3.4–5.3** | attempt 时工具头的速度是目标速度的 4–5 倍，即约 0.4 m/s |
| q_v | 0.05–0.15 | 奖励信号很弱（每次 attempt 约 50–150 分） |
| level | 一直是 0 | 150 个 epoch 内预期如此 |

**调整 1：lead-in 和 follow-through 允许超出 target volume 10 cm**（`volumeMargin`）

- 原因：官方的 delta 采样会把目标夹到 target volume 的表面上，所以很多 strike 点正好贴着边界，lead-in（后退 12 cm）或 follow-through（前进 8 cm）一伸出去就出界。CPU 测试里 strike 点是在整个区域内均匀采样的，可行率有 63%；而实际训练中只有 30%–60%。
- 为什么这样改是合理的：target volume 只是官方采样目标位置的范围，并不是手臂能到达的边界，向外 10 cm 依然在机器人前方的可达区域内。strike 点本身仍然限制在区域内，工具头高于桌面的检查也保持不变。

**调整 2：初始速度范围从 0.05–0.15 m/s 提高到 0.15–0.35 m/s**（最终仍是 0.3–0.6）

- 原因：我原本担心手臂太慢，事实正好相反。官方策略在 attempt 时工具头已经有约 0.4 m/s（`head_speed_on_vel_goals` 平均 0.29 m/s），比原来设的目标速度快 4–5 倍。按 σ = 1 计算，q_v = exp(−4) ≈ 0.02–0.1，奖励几乎没有梯度。把起点提高到接近策略自然的运动速度，课程开始时 |dv|/|v_g| 大约在 0.5–1.5，q_v 就有 0.2–0.6，信号强得多。
- 臂速倍数暂时不变（1.5 → 6）。如果正式训练中 level 升高后 `speed_ratio` 明显小于 1，再提高倍数。

**新增日志 `vel/fd_vs_analytic_rel`**：attempt 时，有限差分速度和解析估计（v_obj + ω × r）之差除以 |v_g|。如果这个值很大，说明 PhysX 根状态的速度不是原点速度（而是质心速度），这正是 3.5 节选择有限差分的原因。这一项只用来交叉检查，不参与训练。

**速度**：冒烟测试在 MIG 上的 fps total 约为 9.3k。

**第二次冒烟测试**（`12_vel_smoke2`，改动后，其余设置相同）：

| 指标 | 第一次 | 第二次 |
|---|---|---|
| infeasible_frac | 0.42–0.69 | **0.00–0.05** |
| speed_ratio | 3.4–5.3 | **1.4–2.0** |
| q_v | 0.05–0.15 | **0.34–0.46** |
| 速度成功率（eps_v = 0.6） | 0–0.05 | **0.14–0.30** |
| 静态目标成功率 | 0.86–0.95 | 0.82–0.99（块统计 2315/2580 = 0.90） |
| fd_vs_analytic_rel | — | 0.34–0.60 |
| fps total（MIG） | 9.3k | 9.3k（零初始化检查为 9.4k，新增代码对速度没有影响） |

- 两处调整都达到了预期：几乎所有速度目标都可行，速度奖励也有了明显的信号。
- 课程块统计：速度成功率为 511/2060 = 0.25，低于升级阈值 0.5，所以 level 保持 0。150 个 epoch 内这是预期的，需要正式训练中策略逐渐学会。
- `fd_vs_analytic_rel` 约为 0.45，即两种速度估计相差约 0.45 × |v_g|（约 0.1 m/s）。这与根状态线速度是质心速度、而不是原点速度的解释一致：工具转动时，ω × r_com 正好是这个量级。这说明在头部用有限差分是必要的。

---

## 9. 正式训练 v1 的结果（`20_vel_ft_v1`）

设置：整块 A100，12288 个环境，6000 个 epoch（约 11.8 亿帧），用时 4 小时 28 分（平均约 73k fps，显存约 18 GB / 40 GB），正常结束（`MAX EPOCHS NUM!`）。最终 checkpoint：`runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth`。

**课程块速度成功率的变化**（每块约 2300 个结束的速度目标；整轮共 1995 个块）：

| 块 | 1 | 101 | 301 | 501 | 801 | 1001 | 1301 | 1601 | 1901 | 最后（1995） |
|---|---|---|---|---|---|---|---|---|---|---|
| 速度成功率 | 0.18 | 0.28 | 0.32 | 0.35 | 0.40 | 0.39 | 0.40 | 0.42 | 0.44 | **0.45** |
| 静态成功率 | 0.85 | 0.91 | 0.89 | 0.88 | 0.88 | 0.88 | 0.90 | 0.88 | 0.89 | **0.89** |

**训练结束时的 attempt 指标**（最后几个打印窗口）：

| 指标 | 值 | 解读 |
|---|---|---|
| level | 0.00（整轮未升级） | 升级要求块成功率 ≥ 0.5，最终是 0.45 |
| attempt_rate | 0.90–0.92 | 绝大多数速度目标都能到达 strike |
| q_v | 0.53–0.54 | smoke 时为 0.34–0.46 |
| \|dv\|/\|v_g\| | 0.69–0.73 | 相对速度误差 |
| speed_ratio | 1.17–1.22 | 速度大小偏快约 20% |
| cos_dir | 0.83–0.84 | 方向偏约 33°，是误差的主要来源 |
| head_err_at_attempt | 5.0 cm | 一直没变 |
| infeasible_frac | 0.02–0.03 | |
| fd_vs_analytic_rel | 0.36–0.39 | |

**结论**

1. **没有遗忘**：静态目标成功率全程稳定在 0.88–0.90，与零初始化检查（0.887）相同。50% 静态目标加小学习率的做法是有效的。
2. **速度控制在学，但很慢**：块成功率从 0.18 涨到 0.45，后半程每 100 个块只涨约 0.01，没有在这一轮跨过 0.5，所以课程停在 level 0（σ = 1、epsKp = 6 cm、锥角 30°、速度 0.15–0.35 m/s、臂速 ×1.5）。
3. **误差主要来自方向，而不是大小**：速度大小偏快约 20%，方向偏约 33°。按 |dv|/|v_g| ≈ 0.7 拆分，大部分来自垂直于 d 的分量。我认为原因是：lead-in 只要求 3 cm，attempt 在离 strike 6 cm 时就触发；而官方策略学的是"直奔目标中心"，侧向偏差就变成了方向误差。速度奖励只在 attempt 那一步给一次，太稀疏，很难教会策略提前在侧向对准。
4. **与 Leo 的差别**：Leo 的奖励同样只在 attempt 时结算速度，但他先用 oracle 做了 BC（DAgger）初始化；这里只有 PPO。

**v2 的候选改动**（待定）：strike 阶段加每步的速度跟踪奖励；lead-in 收紧到 2 cm；新增 attempt 时的侧向偏差和沿 d 方向距离两个诊断量；环境数加到 24576；从 v1 的最终 checkpoint 继续训练。

---

## 10. v2b 的改动（只做了冒烟测试，没有正式训练）

> 本节是 v2b 的设计。冒烟测试表明去掉 lead-in 会严重破坏速度方向，所以正式训练改用 v2（恢复 lead-in，其余改动保留），见第 11 节。

v2b 从 v1 的最终 checkpoint 继续训练。下面的改动都写在 `velocity.yaml` 里，设成 v1 的值就能还原 v1 的行为（`useLeadIn: True`、`denseVelWeight: 0`、epsKp 终点 0.03、epsVFrac 和 σ 终点 0.25）。第 3 节描述的是 v1，与本节不同之处以本节为准。

### 10.1 采纳 Leo 的反馈：课程终点

| 参数 | v1 终点 | v2 终点 | 来源 |
|---|---|---|---|
| epsKp（attempt 阈值） | 3 cm | **1 cm** | Leo 实验实际使用的值（他代码里的默认值忘了改） |
| epsVFrac（速度成功线） | 0.25 | **0.15** | 同上 |
| σ（奖励宽度） | 0.25 | **0.15** | 与 epsVFrac 终点一致：Leo 代码注释中 σ 等于 level 1 的 eps_v。刚好达到成功线时奖励为 exp(−1) ≈ 0.37 × 1000 |

- 这三项只影响课程后期（level 0 时 σ 仍是 1.0），v1 一直停在 level 0，所以它们与 v1 的结果无关。
- 风险：0.6 m/s 时每个控制步移动 1 cm，与 1 cm 的阈值相当，可能一步跨过判定范围。level 升高后要看 `attempt_rate` 是否下降。

### 10.2 去掉 lead-in 中间目标（`useLeadIn: False`，Leo 的建议）

- **Leo 的理由**：lead-in 是从头训练时的补丁；我们从一个已经会 reach 的策略微调，不一定需要。
- **现在的行为**：速度目标一开始就是 strike 位姿；助跑路线由策略自己决定。
- **保留可行性检查**：strike 后方 12 cm、前方 8 cm 的空间仍要可行，工具头不能低于桌面。场景中依然有助跑空间，只是不再强制先到达那个点。
- **与 v1 结论的关系**：v1 的主要误差是方向（约 33°）。我当时猜测原因之一是 lead-in 只要求 3 cm 带来的侧向偏差；去掉 lead-in 后，新的诊断量（10.4）可以直接检验这一点。另一方面，没有 lead-in，策略可能需要从目标前方绕一圈，方向误差也可能变大。这是 v2b 要回答的问题之一。
- critic 的阶段标记那 2 维仍保留（一直显示 strike），网络结构不变，可以直接加载 v1 的权重。

### 10.3 新增：strike 阶段每步的速度跟踪奖励（`denseVelWeight: 3`，上限 `denseVelBudgetFrac: 0.1`）

- **做法**：strike 阶段 attempt 之前的每一步给 3 × q_v(t)，q_v 与 attempt 奖励用同一个公式和同一个 σ。每个目标累计最多 0.1 × 1000 = 100，即 attempt bonus 的 10%。
- **为什么要加**：v1 中速度奖励只在 attempt 那一步给一次，后半程速度成功率每 100 个块只涨约 0.01，方向误差一直很大。稠密奖励让策略在接近目标的整个过程中，都能得到"方向和大小对不对"的反馈。
- **为什么要设上限**：如果不设上限，策略可能故意不触发 attempt，持续沿 d 移动来刷每步奖励（每个目标的计时器有 600 步，600 × 3 = 1800，超过 attempt bonus）。设了 100 的上限后，奖励的大头仍是 attempt bonus。
- 这一项不是 Leo 设计里的内容，是 v2b 新增的。v2b 是同时改了 10.2 和 10.3；如果结果需要拆开看两者各自的作用，再补跑一组"只去 lead-in"（v2a：`denseVelWeight=0`）。

### 10.4 新增诊断量

| 指标 | 含义 | 用途 |
|---|---|---|
| `vel/lateral_at_attempt` | attempt 时工具头偏离目标头部中心、垂直于 d 的距离 | 检验"侧向偏差导致方向误差" |
| `vel/along_at_attempt` | attempt 时沿 d 方向的偏移（负数表示还没到达目标） | 看 attempt 触发得有多早 |
| `vel/v_par_rel` | 速度沿 d 的分量 / \|v_g\| | 速度大小匹配得如何 |
| `vel/v_perp_rel` | 速度垂直于 d 的分量 / \|v_g\| | 方向误差的大小 |
| `bonus/dense_per_strike_step` | strike 阶段平均每步的稠密奖励 | 稠密奖励的实际量级 |

### 10.5 训练设置

| 项 | v1 | v2b | 理由 |
|---|---|---|---|
| 初始权重 | 官方 checkpoint（零扩展） | v1 最终 checkpoint `last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth` | v1 已学到一部分速度控制，静态能力也没有退化 |
| 环境数 | 12288（6 × 2048） | **24576（6 × 4096，与官方相同）** | v1 只用了约 18 GB 显存；每个 SAPG block 回到官方大小 |
| epoch 数 | 6000 | 3500 | 每个 epoch 的数据量翻倍，3500 个 epoch 约 14 亿帧，按约 10 万 fps 估算约 4 小时 |
| 其余 | 学习率 5e-5，critic 预热 20 epoch，successTolerance 0.01 | 相同 | |

**运行**
```bash
git pull
python finetune_velocity/tests/test_cpu.py
# 先在 MIG 上冒烟（约 7 分钟）：
sbatch --export=ALL,NAME=13_vel_smoke_v2b,CKPT=runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# 正常后提交正式训练：
# （v2b 没有提交正式训练；正式训练见第 11 节的 4_train_v2_a100.sbatch）
```

---

## 11. v2b 冒烟测试结果，以及 v2 的最终设置（`31_vel_ft_v2`）

**v2b 冒烟测试**（`13_vel_smoke_v2b`：MIG，768 个环境，150 epoch，从 v1 最终 checkpoint 开始，无 lead-in，有稠密奖励）。同一个 v1 策略，有 lead-in 和没有 lead-in 的对比：

| 指标 | v1 结束时（有 lead-in） | v2b 冒烟（无 lead-in） |
|---|---|---|
| 速度成功率 | 0.45 | **0.03–0.08** |
| cos_dir | 0.83（偏约 33°） | **0.04–0.21（偏约 80°–88°）** |
| q_v | 0.53 | 0.25–0.29 |
| v_par_rel / v_perp_rel | — | 0.08–0.25 / **0.92–1.12** |
| lateral / along（attempt 时） | — | 3.3–3.8 cm / −0.2 到 −0.4 cm |
| speed_ratio | 1.2 | 1.1–1.4 |
| 静态成功率 | 0.89 | 0.83–0.91 |
| dense/step | — | 0.69–0.78 |

**解读**

- 速度几乎全部垂直于 d（`v_perp ≈ 1`、`v_par ≈ 0.1`），attempt 恰好在工具与目标在 d 方向上平齐时触发（`along ≈ 0`），侧向偏差约 3.7 cm。也就是说，工具是从侧面横着进入目标区域的。
- 原因：没有 lead-in 时，策略从上一个目标直接走向 strike 点，这条路线的方向与 d 无关。v1 策略的 0.45 正是靠 lead-in 把它带到 d 的后方。
- 要自己学会"先绕到后方再加速"，策略需要先远离目标，这是很难探索的行为。150 个 epoch 里看不到这种迹象。
- 结论：对**微调**来说，lead-in 不只是从头训练时的补丁，而是决定接近方向的关键。Leo 的判断基于从头训练的经验；这组数据可以反馈给他。

**v2 的最终设置**（正式训练 `31_vel_ft_v2`）

| 项 | v1 | v2 |
|---|---|---|
| lead-in | 有（12 cm，3 cm 内算到达） | **有**（与 v1 相同） |
| 稠密速度奖励 | 无 | **3 × q_v / 步，每个目标上限 100**（10.3） |
| epsKp 终点 | 3 cm | **1 cm**（Leo） |
| epsVFrac 终点 | 0.25 | **0.15**（Leo） |
| σ 终点 | 0.25 | **0.15**（与 epsVFrac 一致） |
| 新诊断量 | 无 | **lateral / along / v_par / v_perp / dense**（10.4） |
| 初始权重 | 官方 checkpoint | **v1 最终 checkpoint** |
| 环境数 | 12288 | **24576** |
| epoch | 6000 | 3500 |

v2 与 v1 在课程开始阶段（level 0）的唯一行为差别是稠密奖励，所以 v2 的结果可以直接归因于稠密奖励。三个终点值只在 level 升高后才起作用。

**v2 冒烟测试**（`14_vel_smoke_v2`：MIG，768 个环境，150 epoch，从 v1 最终 checkpoint 开始）最后 5 个打印窗口：

| 指标 | 值 |
|---|---|
| 速度成功率 | 0.34–0.61（每个窗口只有 16 步，波动大） |
| q_v | 0.51–0.59 |
| cos_dir | 0.81–0.90 |
| v_par_rel / v_perp_rel | 0.94–1.24 / 0.41–0.55 |
| lateral / along（attempt 时） | 1.4–2.0 cm / −4.0 到 −4.7 cm |
| 静态成功率 | 0.84–0.93 |
| dense/step | 1.20–1.36 |

- 恢复 lead-in 后，各项指标回到 v1 结束时的水平（cos 约 0.83，成功率约 0.45），稠密奖励也在正常发放。
- 新诊断量第一次给出了方向误差的来源：attempt 在离目标沿 d 还有约 4.4 cm 时触发，此时侧向偏差约 1.7 cm。如果策略这时正朝目标中心收拢，方向就会偏 atan(1.7/4.4) ≈ 21°，可以解释 v_perp/v_par ≈ 0.5（约 27°）的大部分。剩余部分可能来自工具转动带来的速度（`fd_vs_analytic_rel` 约 0.4）。
- 由此预测：随着课程把 epsKp 从 6 cm 收紧到 1 cm，attempt 会更靠近目标，侧向收拢造成的方向误差应该减小，但对侧向对准的要求会更高。

**以后可以试的方向**（回应 Leo 想去掉 lead-in 的意图）：不设显式的中间目标，而是先采样方向 d，再把 strike 点放在上一个目标沿 d 前方 10–15 cm 处。这样工具本来就在 strike 点的后方，直线接近的方向自然正确。代价是接近途中工具还在转动，会给工具头带来额外的转动速度。

**运行**
```bash
git pull
# 冒烟（MIG，约 7 分钟）
sbatch --export=ALL,NAME=14_vel_smoke_v2,CKPT=runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# 正常后：
sbatch finetune_velocity/slurm/4_train_v2_a100.sbatch
```

---

## 12. 正式训练 v2 的结果（`31_vel_ft_v2`）

设置：整块 A100，24576 个环境，从 v1 最终 checkpoint 开始，3500 个 epoch（约 14 亿帧），用时 4 小时 21 分，正常结束。平均速度 97.6k fps；显存峰值 26.4 GB / 40 GB（训练前按线性外推的估计约 30 GB）。最终 checkpoint：`runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth`。

**课程**：共 1736 个块（每块约 3000–3500 个结束的速度目标），升级两次，没有降级：

| 时间点 | 块成功率 | 事件 |
|---|---|---|
| 第 1 块 | 1571/3048 = 0.515 | 升到 level 0.05（从 v1 继承的能力，加上稠密奖励） |
| 第 51–1201 块 | 0.41–0.49，大多为 0.45–0.47 | 停在 0.05 |
| 约第 1220 块 | 1763/3511 = 0.502 | 升到 level 0.10 |
| 第 1251–1736 块 | 0.44–0.48 | 停在 0.10，直到结束 |

**训练结束时的指标**（level 0.10，对应 σ ≈ 0.92、epsVFrac ≈ 0.555、epsKp ≈ 5.5 cm、锥角 45°、速度 0.165–0.375 m/s、臂速 ×1.95）：

| 指标 | v1 结束（level 0） | v2 结束（level 0.10） |
|---|---|---|
| 速度成功率 | 0.45 | 0.45–0.48 |
| q_v | 0.53 | 0.53–0.54 |
| \|dv\|/\|v_g\| | 0.70 | 0.64–0.66 |
| speed_ratio | 1.2 | 1.11–1.15 |
| cos_dir | 0.83 | 0.84 |
| v_par_rel / v_perp_rel | — | 0.95–0.99 / 0.43–0.44 |
| lateral / along（attempt 时） | — | 1.7 cm / −3.9 到 −4.0 cm |
| head_err_at_attempt | 5.0 cm | 4.5 cm |
| 静态成功率 | 0.89 | **0.91** |
| dense/step | — | 1.28–1.29 |

**结论**

1. **没有遗忘，静态能力略有提升**：静态成功率 0.90–0.92，高于 v1 的 0.89。
2. **速度大小基本学会了**：沿 d 的速度分量 v_par ≈ 0.97 |v_g|，速度大小比从 1.2 降到约 1.13。
3. **方向误差几乎没有改善，是主要瓶颈**：cos 0.83 → 0.84，垂直分量 v_perp ≈ 0.44 |v_g|（约 24°）。在 level 0.10 时成功线是 |dv| < 0.555 |v_g|，光是垂直分量就用掉了大部分余量，所以成功率卡在约 0.46，课程升级主要靠块与块之间的随机波动（两次升级的块成功率都只有 0.50–0.52）。
4. **方向误差的来源已经基本确定**：attempt 时工具头侧向偏离 strike 直线约 1.7 cm，沿 d 方向还差约 3.9 cm。如果策略此时朝目标中心收拢，方向会偏 atan(1.7 / 3.9) ≈ 23.6°；按 speed_ratio 1.13 计算，v_perp ≈ 1.13 × sin(23.6°) ≈ 0.45 |v_g|，与观测到的 0.43–0.44 几乎完全吻合。也就是说，**策略没有沿着 strike 直线运动，而是在最后几厘米朝目标点修正侧向偏差**，这个修正本身就是方向误差。
5. **稠密奖励的作用有限**：它让速度大小更准，但每步的 q_v 主要由误差大小决定，对"沿直线接近"的引导很弱。
6. 按目前的速度，课程走完 20 级不现实；继续堆训练时长意义不大，需要针对侧向对准改设计（第 13 节，待定）。

---

## 13. v3 之前的诊断：侧向偏差是从哪里来的

**问题**：v2 中 attempt 时工具头偏离 strike 直线约 1.7 cm，这几乎完全解释了方向误差（第 12 节）。v3 的候选改动有两个：
- **A**：把 lead-in 的到达容差从 3 cm 收紧到 1.5 cm；
- **B**：在 strike 阶段加沿直线运动的 shaping。

只用 A 的前提是：**attempt 时的侧向偏差主要是从到达 lead-in 那一刻继承来的**。
- 支持这个前提的理由：lead-in 只要求 3 cm、不要求停留，策略又是从上一个目标赶过来、带着与 d 无关的侧向速度进入 lead-in 的，然后只有 12 cm 的助跑距离。
- 但偏差也可能是助跑途中才产生的，比如工具转动、冲过 lead-in 后过冲。这种情况下 A 帮助不大，需要 B。

**新增诊断量**（在到达 lead-in 的那一步，相对于 strike 直线测量；这条直线过 strike 时工具头的中心，方向为 d）：

| 指标 | 含义 |
|---|---|
| `vel/lateral_at_leadin` | 工具头离 strike 直线的距离 |
| `vel/along_at_leadin` | 沿 d 方向的偏移（理想值约 −12 cm） |
| `vel/v_par_rel_at_leadin` / `vel/v_perp_rel_at_leadin` | 速度沿 d / 垂直于 d 的分量，除以 \|v_g\| |

**判断方式**：用 v2 的最终策略在 MIG 上跑一次 smoke，训练设置不变，课程从 level 0.10 开始。
- **attempt 时的侧向偏差 ≲ 到达 lead-in 时的**：偏差是继承来的，v3 用 A。
- **attempt 时的侧向偏差明显更大**：偏差在助跑途中产生，v3 用 B（或 A+B）。
- 同时参考到达 lead-in 时的垂直速度：如果它很大，说明策略是斜着冲过 lead-in 的。

```bash
sbatch --export=ALL,NAME=15_vel_smoke_diag,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth,EXTRA=task.env.velocity.curriculum.initLevel=0.1 \
    finetune_velocity/slurm/2_smoke_mig.sbatch
```

**诊断结果**（`15_vel_smoke_diag`：MIG，768 个环境，150 epoch，从 v2 最终策略开始，level 0.15，最后 5 个打印窗口）：

| | 到达 lead-in 时 | attempt 时 |
|---|---|---|
| 侧向距离 lateral | 1.5–1.7 cm | 1.7–2.1 cm |
| 沿 d 的位置 along | −10.9 到 −11.1 cm | −3.1 到 −3.7 cm |
| 沿 d 的速度 v_par / \|v_g\| | **−0.26 到 −0.37** | 0.90–1.09 |
| 垂直速度 v_perp / \|v_g\| | **0.55–0.72** | 0.40–0.55 |

其余指标与 v2 结束时相近：速度成功率 0.24–0.51，cos 0.72–0.87，静态成功率 0.87–0.95。

**解读**

1. **侧向位置不是问题**：到达 lead-in 时侧向偏差已经只有约 1.6 cm，到 attempt 时约 1.9 cm，几乎不变。所以把 lead-in 容差从 3 cm 收紧到 1.5 cm（原方案 A），对侧向位置几乎没有作用。
2. **问题在于到达 lead-in 时的速度**：沿 d 的速度是**负的**（约 −0.3 |v_g|），也就是工具是**倒着**、从 strike 那一侧退到 lead-in 的；同时还有约 0.6 |v_g| 的侧向速度。原因是上一个目标在 strike 点附近（delta 采样距上一个目标 ≤ 10 cm），而 lead-in 在 strike 后方 12 cm，所以策略要往 −d 方向走才能到达 lead-in；又因为不要求停留，一进入 3 cm 范围就立刻切换到 strike。
3. 所以策略在 12 cm 的助跑里，要先抵消往回走和横向的速度，再沿 d 加速。侧向距离的大小基本没变，但横向速度在这段时间里一直存在，工具头在直线两侧来回穿过，到 attempt 时仍有约 0.46 |v_g| 的垂直速度。
4. **结论**：方向误差的根源是"助跑开始时的运动状态不对"，而不是起点位置不准。原方案 A 不对症；B（沿直线的 shaping）也只能间接处理这个问题。

---

## 14. 下一版设计：带速度的平滑轨迹目标（进行中，分支 `trajectory-goals`）

**为什么要改设计**：第 13 节的诊断说明，方向误差的根源是**目标序列在动力学上不连贯**：策略是倒着、斜着进入助跑的。另一种改法是"lead-in 设成静态目标、停稳后再击打"，但那只能训练出"停 → 击打"的单次击打动作，对擦、扫、连续多段运动这类长程任务没有帮助，偏离了项目"通用的速度条件化工具操作"的目标。（已向 Leo 征求意见。）

### 14.1 已确定的设计

| 决定 | 内容 | 理由 |
|---|---|---|
| 目标形式 | 一串路点，每个都带位姿和工具头速度；速度为 0 的路点就是官方静态目标（1.5 cm、停 10 步） | 静态目标、单次击打、扫、擦都是同一框架的特例；前一个路点总在当前路点后方，速度方向指向它，不会再"倒着助跑" |
| 目标序列 | 抓起工具 → 若干"块"；静态块（官方 delta 目标）占 **40%**，运动块 = 设定位姿（静态）→ 带速度的路点 → 终点停点（静态） | 保留官方"到达并停稳"的结构，防止遗忘 |
| 推进方式 | **按事件推进**：到达（keypoint 距离 ≤ eps_kp）**或越过**路点的法平面，都算经过；偏离超过约 15 cm 就放弃这一块，直接跳到终点停点 | 与 SimToolReal 一致；有"越过"这个条件，擦边错过时不必掉头回来补 |
| 前瞻 | 观测中加入**下一个**路点（相对 keypoint 位置 + 速度，15 维，零初始化） | 路点每隔几步切换，观测还有最多 3 步的延迟，需要提前知道下一个路点 |
| 奖励 | 静态路点用官方奖励；运动路点在经过时给 B × q_pos × q_v，一块内所有运动路点合计约 1000；**去掉 v2 的稠密速度奖励** | 每个运动路点本身已经足够"稠密"；奖励总额与块的长短无关 |
| 训练方式 | 在 SimToolReal 上**微调**，不从零开始 | 抓取、握持、抗干扰都已学会；算力和时间有限；对照实验更干净 |
| 起点模型 | **待定**：等 v2 的 DexToolBench 评估结果 | 若 v2 没有遗忘就从 v2 开始，否则从官方模型开始 |

### 14.2 轨迹采样器（`isaacgymenvs/tasks/simtoolreal/trajectory_goals.py`，纯 torch）

- **路径定义在工具头中心上**，由 1 到 n 段拼接而成，段与段之间切线连续。两种段：
  - **弯曲段**：三次 Bézier 曲线，姿态平滑插值到一个随机转动；
  - **划弧段**：工具绕手腕附近的转动中心做刚体转动，工具头沿圆弧运动，以转动为主（锤子挥动、翻铲子）。
- **速度曲线**：从静止平滑加速（五次 smoothstep）、经过平台段、再平滑减速到静止。加减速段的比例随机（减速段短的更像击打），峰值速度受加速度上限（3 m/s²）约束。每个路点的目标速度 = 路径切线 × 该点的速度大小，所以整条序列在动力学上是连贯的。
- 路点间距约 3 cm（0.5 m/s 时约每 4 个控制步一个路点）；可行性检查与 v1/v2 相同，扩展到整条路径。
- 课程（level 0 → 1）：峰值速度上限 0.35 → 0.6 m/s；弯曲 0° → 90°；每段转动 0° → 150°；划弧比例 0 → 40%（最大扫过角 0° → 180°）；每块段数 1 → 1–6；起始方向锥角 30° → 180°；另有 25% 的下击。
- CPU 测试：`finetune_velocity/tests/test_trajectories.py`，检查速度上限、终点静止、加速度上限、路点间距、速度沿切线、位姿一致、可行性、level 0 为直线且不转动。

### 14.3 用 DexToolBench 检查覆盖范围（`finetune_velocity/tools/compare_dextoolbench.py`）

DexToolBench 的轨迹只有位姿、没有时间戳，所以只能比较几何形状。**原则：DexToolBench 是覆盖范围的下限，不是训练目标**，采样范围应包住它并留有余量，避免只对这 24 个任务有效。

| 指标 | DexToolBench（24 个任务） | 采样器 level 1 |
|---|---|---|
| 每厘米工具头位移对应的姿态变化，中位数 / 第 90 百分位 | 3.4 / 15.9 °/cm | 3.8 / 7.0 °/cm |
| 每 3 cm 的转弯角，中位数 / 第 90 百分位 | 17° / 129° | 12° / 34° |
| 工具头路程 / 手柄路程，中位数 / 第 90 百分位 | 1.03 / 1.52 | 1.08 / 1.76 |
| 一次连续运动的长度，中位数 / 最大 | 0.79 / 1.41 m | 0.29 / 1.49 m |

图：`finetune_velocity/figures/geometry_vs_dextoolbench.png`，以及采样示例 `finetune_velocity/figures/trajectory_chunks.png`（`finetune_velocity/tools/plot_trajectories.py`）。

**已知差距和局限**

1. **> 90° 的急转弯（往返）**：在物理上需要先停下来，所以设计成"停 → 下一块"，而不是放在一块之内。也正因为如此，单块的长度比 DexToolBench 一整条任务短。
2. **原地旋转**（螺丝刀 spin，转动速率第 90 百分位 15.9 °/cm 主要来自它）：工具头线速度接近 0，"工具头线速度"这个接口表达不了，需要以后加角速度目标。
3. **速度大小**没有真实数据可以校准，沿用 Leo 的 0.3–0.6 m/s。level 1 时，受加速度上限和路径长度的约束，峰值速度平均约 0.37 m/s，第 90 百分位约 0.5 m/s。
4. 训练中工具不接触任何物体；"速度条件能帮助用力"只能通过接触任务的评估来验证。
5. 用 DexToolBench 校准几何分布、又用它评估静态任务，存在轻微的数据泄漏；泛化能力的结论应以没有参与校准的任务（如 Leo 的 plate / nail / sweep）为准。

### 14.4 接下来

1. 接入环境：路点队列、按事件推进（含"越过"判定和放弃机制）、奖励、前瞻观测、critic 的阶段信息、诊断量、课程。
2. 让扩展脚本和启动脚本支持任意的旧观测维度（起点可能是 v2 的 149 维，也可能是官方的 140 维）。
3. 定下起点模型，然后 MIG smoke → A100 正式训练。
4. 稍后再做：独立的测试轨迹集（四类典型运动，加上超出训练范围的压力测试）。

---

## 15. 轨迹目标的环境实现（`SimToolRealTrajectory`）

| 文件 | 内容 |
|---|---|
| `isaacgymenvs/tasks/simtoolreal/trajectory_env.py` | 新任务，继承 `SimToolRealVelocity`（沿用工具头速度、速度观测、臂速倍数、课程类和观测钩子），替换目标逻辑 |
| `isaacgymenvs/tasks/simtoolreal/trajectory_goals.py` | 采样器（第 14 节），以及判定"经过"路点的纯函数 `waypoint_pass`（有 CPU 测试） |
| `finetune_velocity/trajectory.yaml` | 全部参数和课程范围 |
| `finetune_velocity/launch_from_pretrained.py` | 新增 `--task trajectory`；权重扩展改为通用：按任务需要的输入维度，自动补齐 checkpoint 缺少的部分（官方 140/162 → 164/189，或 v2 的 149/173 → 164/189） |
| `finetune_velocity/slurm/6_train_traj_a100.sbatch` | 正式训练；smoke 用 `2_smoke_mig.sbatch` 加 `TASK=trajectory` |

**目标的阶段**（`phase`）：PLAIN（静态块）、SET（设定位姿，静态）、MOVE（运动路点）、END（终点停点，静态）。
- PLAIN、SET、END 都用官方的停留规则，只有这三种会计入 `successes`，这样官方"每个 episode 最多 50 个目标"的含义保持不变。
- MOVE 路点"经过"（到达或越过）时，奖励为 B × q_pos × q_v，其中 B = 1000 / 该块的运动路点数；偏离超过 15 cm 就放弃这一块，直接跳到 END。
- 每次目标前进，每个目标的计时器（600 步）都重新开始。

**新增观测**
- `goal_lookahead`（15 维，策略和 critic 都有）：下一个路点的 keypoint 相对工具当前 keypoint 的位置（12 维），加上下一个路点的速度除以 0.5 m/s（3 维）。在 SET 阶段，下一个路点是第一个运动路点；在静态目标上，就是当前目标本身。
- `traj_progress`（1 维，只给 critic）：当前块剩余运动路点的比例。
- `velocity_phase` 沿用 v2 的 2 维，现在含义是（0，是否在运动路点上）。

**课程**：判定依据是运动路点的成功率，即位置在 eps_kp 内且速度误差 < eps_v × max(|v_g|, 0.1)，每块至少 4096 个样本；静态保护不变。

**日志**：`[trajectory] step ...` 这一行，以及 TensorBoard 中的 `traj/*`，包括：
- 路点成功率、到达比例、放弃率；
- q_pos、q_v、v_par、v_perp、侧向偏差；
- 工具头速度与目标速度；
- 完成、失败的块数，不可行比例，运动步数占比。

**运行**
```bash
# smoke（MIG）：从 v2 或官方模型开始都可以
sbatch --export=ALL,TASK=trajectory,NAME=16_traj_smoke,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# 正式训练（A100），CKPT 取决于起点模型的决定
sbatch --export=ALL,NAME=40_traj_v1,CKPT=<checkpoint> finetune_velocity/slurm/6_train_traj_a100.sbatch
```

## 16. 轨迹 smoke 1（`16_traj_smoke`，作业 24298137）和两处修改

这次 smoke 在 MIG 上从 v2 的最终 checkpoint 开始，正常跑完、没有报错，说明整套流程（权重扩展、新观测、阶段、路点判定、课程、日志）在 Isaac Gym 里都能跑通。

**正常的部分**
- 静态成功率 0.91–0.95，停留目标没有退化。
- 放弃率 0–0.02，完成的块远多于失败的块。
- 运动路点上工具头的平均速度（0.20–0.23 m/s）和目标平均速度（0.22–0.23 m/s）一致。

**问题 1：路点提前前进。**
- 98–100% 的"经过"都是由"到达"条件触发的，而且触发时工具头离路点还差约 4.4 cm（`along −4.4 cm`，keypoint 距离 5.1 cm）。
- 原因："到达"用的是课程容差 eps_kp，level 0 时是 6 cm，而路点间距只有 3 cm。容差比间距还大，工具落后一两个路点也能"到达"，目标就继续往前走，奖励实际上在奖励落后。
- 改法：把"前进规则"和"成功规则"分开。
  - 目标前进的条件：工具头越过路点的法平面，或者 keypoint 距离 ≤ `reachDist` = 1.5 cm。1.5 cm 是间距的一半，所以工具落后整整一个路点时，目标不可能前进。
  - 课程容差 eps_kp（6 cm → 1 cm）只用来判断这次经过算不算成功（位置在 eps_kp 内，且速度误差 < eps_v × max(|v_g|, 0.1)），不再决定目标什么时候前进。
  - 经过时的奖励不变（B × q_pos × q_v）。因为现在经过发生在离路点更近的地方，q_pos 是在更有意义的位置上算的。

**问题 2：在运动路点上的时间太少（5–8% 的步数）。**
- 大部分时间花在静态停留上：每个运动块需要两次"移过去并停住"（之前的设定位姿和之后的终点），再加上本来就有 40% 的静态块，速度跟踪的学习信号被稀释了。
- 改法：**串联块**。一个块的终点停稳之后，以 `chainProb` = 0.5 的概率直接从这里开始下一个运动块：目标直接跳到新块的第一个运动路点，不再先去新的设定位姿。
  - 终点本来就是静止状态，可以作为下一块的合法起点，每个串联块省掉一次移动和一次停留。
  - 这样还会出现"停 → 运动 → 停 → 运动"的连续动作，和长程工具使用（连续几下击打、来回扫）更像。
  - 代价：串联块不能是"先转向朝下"的下击，因为那需要先转动工具姿态，也就需要一次停留。所以串联块的 `down_frac` = 0，下击仍然来自从新设定位姿开始的块。
  - 另外 50% 的终点，以及所有 PLAIN 目标，都和以前一样走官方路径：生成新的 delta 目标，它可能成为新块的设定位姿。
  - 新统计量 `traj/chained_frac`（`[trajectory]` 行里的 "chained"）是已开始的块中串联块的比例，预计约为 0.5 × 走到终点的块所占比例。

**smoke 2 的预期**
- 由"到达"触发的经过比例大幅下降（大部分变成越过），经过时的 `along` 和 keypoint 距离明显变小。
- 运动路点上的步数占比上升。
- `chained` 约为 0.5。
- 静态成功率仍保持在 0.9 左右。

```bash
sbatch --export=ALL,TASK=trajectory,NAME=17_traj_smoke2,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
```

**smoke 2 结果（`17_traj_smoke2`，作业 24298309，150 epoch，level 0）**：两处修改都按预期生效。

| | smoke 1 | smoke 2 |
|---|---|---|
| 由"到达"触发的经过比例 | 0.98–1.00 | 0.44–0.57（其余是越过） |
| 运动路点步数占比 | 0.05–0.08 | 0.16–0.19 |
| 已开始块中串联块的比例 | – | 0.24 → 0.47（随着块走到终点而上升） |
| 静态成功率 | 0.91–0.95 | 0.90–0.95 |
| 放弃率 | 0–0.02 | 0–0.01 |
| 工具头 / 目标速度（m/s） | 0.20–0.23 / 0.22–0.23 | 0.16–0.18 / 0.20–0.22 |

- 路点成功率约 0.40（q_pos 0.67，q_v 0.49），课程停在 level 0（1713/4181 < 0.5）。速度跟踪是短板：|dv|/|v_g| ≈ 0.84，v_par ≈ 0.87，v_perp ≈ 0.55，而侧向偏差只有约 1.1 cm。也就是说工具头基本在路径上，但速度方向在晃。现在目标只有在工具真正到达后才会前进，所以工具头速度比目标慢约 20%。这正是正式训练要学的东西，150 epoch 还看不出学习趋势。
- 即使在 level 0，也有约 23–32% 的采样块不可行（会退回普通静态目标，所以实际运动块比例约为 0.6 × 0.72 ≈ 0.43）。这是代价，不是 bug；需要的话可以调大 `tries`。

**smoke 2 之后的修改（只改配置）**
- `chainProb` 0.5 → 0.75：平均每串从 2 段变成 4 段，省掉更多"去新设定位姿再停住"的目标。预计 level 0 的运动步数占比从 16–19% 提到 25–30%，之后随课程升级、轨迹变长继续上升。
- `tries` 8 → 16：每个块多试几次采样，降低 23–32% 的不可行比例，只在目标重置时多算一点。如果不可行主要是因为设定位姿贴着工作空间边缘，效果可能有限。
- `downFrac` 0.25 → 0.5：串联块不会朝下开始，而 chainProb 为 0.75 时只有约 1/4 的块从新设定位姿开始。提高这部分块的下击比例，让下击在所有块中仍占约 12%，和之前一样。
- 40% 静态块（`motionBlockProb` 0.6）保持不变：停留就是官方技能，保留它可以防止遗忘。

## 17. 如果正式训练效果不好：该看哪个参数

参数很多，但可以分成四组，它们的影响方式差别很大。日志是按这些组拆开的，所以每种失败都能对应到某一组，而不是盲目地把所有参数都试一遍。

| 组 | 参数 | 作用 | 敏感程度 |
|---|---|---|---|
| 任务定义 | vMax、bendDeg、rotMaxDeg、nSegMax、pArc、arcMaxDeg、工作空间 | 决定策略要学**什么**。按 DexToolBench 的覆盖范围和真实工具动作标定（第 14 节），不是为了刷分调的 | 改了就等于换了问题；只有评测显示覆盖不够时才改 |
| 判定与奖励 | epsKp、epsV、sigmaPos、sigmaV、passBudget、reachDist、vFloor | 经过路点怎么打分、课程什么时候升级 | 最敏感；学习停滞时首先怀疑这一组 |
| 采样配比 | motionBlockProb、chainProb、downFrac、tries | 各类目标出现的频率 | 主要影响学习速度；只要在约 2 倍范围内，各类目标都会经常出现，最终效果应该不太依赖它 |
| 优化 | lr、critic warmup、环境数 | 沿用 v1、v2，训练一直稳定 | 低；只有训练不稳定时才改 |

| 日志里的现象 | 可能原因 | 该改什么 |
|---|---|---|
| 课程卡在某一级，路点成功率不涨 | 这一级的容差太严，或奖励太平 | 判定组：先看是 q_pos 低还是 q_v 低，再调 epsKp/sigmaPos 或 epsV/sigmaV，或者把课程步长调小 |
| 位置好（侧向偏差小、q_pos 高）但速度差（q_v 低、v_perp 高） | 速度项太弱 | sigmaV，或经过奖励里速度项的权重 |
| 静态成功率掉到 0.8 以下 | 运动太多，或遗忘 | 采样配比（多一些静态、降低 chainProb）或降低 lr |
| 放弃率高 | 轨迹对当前等级太难 | 课程范围或步长 |
| 不可行比例高 | 设定位姿贴近工作空间边缘 | tries、volume margin |
| 训练指标好，但在单独的测试轨迹上差 | 覆盖不够，不是调参问题 | 任务定义组 |
| DexToolBench 比官方模型差 | 静态技能遗忘 | 采样配比或 lr |

有两点可以限制试错的次数：
- 项目要回答的问题是：在同样的评测下，带速度的目标相比基线有没有帮助。为此需要一个合理、稳定的设置，而不是最优设置。
- 应该在正式训练之前就定好成功标准（最终等级下，单独测试轨迹集上的路点成功率；DexToolBench 不比官方模型差），这样不同的训练之间才能在同一标准下比较。

## 18. DexToolBench：v2 与官方模型对比（决定轨迹训练的起点模型）

24 个物体/任务组合，每个 10 个 episode，指标是平均达到的目标比例。官方模型用它自己的配置；v2 固定在课程等级 0.10（臂速 ×1.95，也就是它训练结束时的工作点）。

| 类别 | 官方 | v2 |
|---|---|---|
| hammer | 98.7% | 100.0% |
| spatula | 93.6% | 86.3% |
| eraser | 88.4% | 100.0% |
| screwdriver | 89.2% | 94.0% |
| marker | 100.0% | 95.6% |
| brush | 84.4% | 96.4% |
| **总体** | **92.4%** | **95.4%** |

变化最大的组合（官方 → v2）：flat_eraser wipe_c 53.4 → 100，blue_brush sweep_forward 73.8 → 92.4，blue_brush sweep_right 68.1 → 94.3；下降的有 flat_spatula flip_over 77.8 → 45.3，staples_marker draw_smile 100 → 82.2。

- 没有系统性遗忘的迹象：总体高 3 个百分点，四类上升、两类下降。每个组合只有 10 个 episode，单个组合噪声很大，这两处下降不一定是真的。
- 注意：v2 用的是臂速 ×1.95，官方模型是 ×1，所以这是各自在自己工作点上的比较，不是同一条件下的比较。
- 决定：轨迹训练从 v2 的最终 checkpoint 开始。它没有遗忘，已经有速度输入和更快的手臂，而且从它开始的轨迹 smoke 静态成功率保持在 0.90–0.95。因此最终模型的来源是：官方 → v2（速度微调 3500 epoch）→ 轨迹微调。之后可以补一个从官方模型开始的训练作为消融。

## 19. v3 正式训练（`40_traj_v1`）：设置、状态和评估计划

**状态**：已提交到完整 A100，正在排队。

**设置**

| | 取值 |
|---|---|
| 起点模型 | v2 最终 checkpoint（`31_vel_ft_v2`，第 3500 epoch），选择理由见第 18 节 |
| 输入 | 用零权重从 149/173 扩展到 164/189（策略/critic）：`goal_lookahead`（15 维）和 `traj_progress`（1 维，只给 critic） |
| 规模 | 24576 个环境，3500 epoch，每 250 epoch 存一次 checkpoint，限时 8 小时 |
| 优化 | actor lr 5e-5，前 20 个 epoch 只训练 critic |
| 目标配比 | 40% 官方静态块；60% 运动块（设定位姿 → 间隔 3 cm 的运动路点 → 终点停点）；终点停稳后，75% 直接串联进下一块 |
| 轨迹 | Bezier 弯曲段和类似手腕转动的弧线段，切线连续，速度曲线的加速度上限为 3 m/s²；课程从直线、慢速（level 0）逐步放宽到最多 6 段、90° 弯曲、180° 弧线、150° 转动、0.6 m/s（level 1） |
| 路点判定 | 越过路点的法平面，或距离在 1.5 cm 内时前进；每次经过给奖励 B × q_pos × q_v；成功 = 位置在 epsKp（6 → 1 cm）内，且速度误差小于目标速度的 epsV（60% → 15%） |
| 课程 | 运动路点成功率 ≥ 0.5 时升 0.05 级（低于 0.2 时降级），前提是静态成功率 ≥ 0.5；臂速 ×1.5 → ×6 |
| 完整配置 | `finetune_velocity/trajectory.yaml` |

**训练日志要看什么**：课程等级有没有上升；路点成功率、q_v 和 v_perp（smoke 里速度跟踪是短板）；静态成功率是否保持在约 0.8 以上（没有遗忘）；运动路点的步数占比（level 0 预计约 25–30%，随等级上升）。哪种现象该看哪个参数，见第 17 节。

**评估计划（正在设计）**
- DexToolBench 只测位姿跟踪，可以确认没有遗忘，但回答不了项目的问题。空中的轨迹跟踪也只是手段：速度跟得好，不等于力用得好。
- 主要评估应该是**有接触、能测物理结果的任务**，因为目标速度是我们间接控制力的方式：
  - 冲击（钉钉子、击打物体）：传出去的冲量取决于接触时工具头的速度。测每次击打钉子进去多深，或被击中的物体滑出多远；
  - 带阻力的运动（扫、推、刮）：要维持目标速度就必须使出足够的力，只看位姿的策略容易减速或停住。测扫进去多少、工具会不会停住；
  - 准静态按压（用力擦）作为对照：这里的力主要取决于目标比表面低多少，预计差别不大。
- 最直接的指标是**可控性**：给几个不同的目标击打速度，看结果（钉子深度、滑行距离）是否随它单调、稳定地变化。只看位姿的策略做不到按指令调节力度。
- 在固定的测试轨迹上测空中跟踪，作为辅助诊断：如果接触任务失败，可以区分是"跟不上速度"，还是"跟得上，但一碰到东西就乱了"。
- Leo 的盘子、钉子、扫地任务和这个计划正好对应。如果我们的策略能在他的环境里评估，就用他的任务，还能和他的方法直接对比。待确认：任务和成功标准怎么定义；Isaac Gym 的 SimToolReal 策略（KUKA + Sharpa 手，164 维输入）能不能在他的环境里运行，还是需要在 Isaac Gym 里重建这些任务。

**已知风险**：训练中完全没有和外部物体的接触，策略只学了在空中按速度移动工具。冲击类任务大概率能受益，因为接触前一刻的速度决定了冲量；持续受阻的任务可能不行，因为策略从来没感受过阻力，可能会减速。如果评估证明是这样，下一步就是在训练里加入有阻力的接触物体。

**暂缓：只用位姿的对照训练。** 如果 v3 在接触任务上比官方模型好，再跑一次相同的轨迹训练，只是把速度输入置零，并去掉经过奖励里的速度项（相当于给只看位姿的策略同样的训练）。只有这个对比能说明提升来自速度信息，而不是来自练过连续运动。如果 v3 没有提升，这次训练就没必要，所以等 v3 结果出来再定。

## 20. v3 的结果、诊断，以及 v3.1

**v3（`40_traj_v1`，作业 24298425）：3500 epoch 用 4 小时 40 分正常跑完，但没有学会速度跟踪。**

| | v3，从约第 250 epoch 到结束 |
|---|---|
| 课程等级 | 0.05（开头升了一级，之后约 3250 个 epoch 一直没动） |
| 路点成功率 | 0.45–0.46（升级门槛 0.5） |
| 经过时的 q_pos / keypoint 距离 | 0.66 / 2.2 cm（容差 5.8 cm，位置没问题） |
| q_v / \|dv\|/\|v_g\| | 0.50 / 0.81（速度合格线 0.58，卡在速度上） |
| v_par / v_perp（相对目标速度） | 1.06 → 1.23 / 0.52–0.55 |
| 经过时的侧向偏差 | 1.2 cm |
| fd_vs_analytic_rel | 0.48 |
| 静态成功率 | 0.94–0.95（没有遗忘） |
| 运动路点的步数占比 | 0.21 |

诊断：
1. **是抖动，不是方向错。** 横向速度是目标速度的一半，但横向**位置**偏差只有 1.2 cm。v3 用单步差分（1/60 秒）计算工具头速度，它和 PhysX 刚体速度之差达到目标速度的 48%，和 v_perp 差不多大。平滑运动时两者应该只差约 10–15%（3 m/s² × 半个控制步）。最可能的原因是手里的工具在控制频率上有毫米级抖动：每步 1 mm 就是 0.06 m/s，约为目标速度的 30%。这样不管策略怎么做，速度判定都有约一半的时间过不了。（不能完全确定：作为对照的解析速度本身可能有偏差，因为根速度可能是质心速度。v3.1 记录了直接的检验。）
2. **越走越快。** v_par 在训练中从 1.0 涨到 1.23。每经过一个路点就给一次奖励，而工具一到路点目标就前进，所以走得越快，每秒经过的路点越多。速度误差又被抖动主导，快 20% 带来的 q_v 损失很小（|dv| 0.53 → 0.57），所以走快是划算的。

Leo 的轨迹实验（pose-velocity 仓库，`--goal-mode trajectory`，MuJoCo，工具焊在手上，从零训练 PPO）1000 万步达到 level 0.2，而随机目标点停在 level 0。他的设计里也有逐步的速度跟踪项和 0.1/0.2/0.4 秒的预览，支持下面三处修改中的两处。抖动这一处他的结果说明不了：他的工具头速度是 MuJoCo 直接算的焊接工具速度。

**v3.1 的修改**（`trajectory.yaml`；新配置项的默认值等于 v3 的行为）

| 修改 | 设置 | 理由 |
|---|---|---|
| 工具头速度改用短窗口平均，奖励、成功判定、观测都用它 | `velWindow: 3`（50 ms） | e mm 的位置抖动在速度上变成 e/(k·dt)，3 步窗口降到 1/3。需要用力的任务里，冲量取决于工具的动量，不取决于毫米级抖动。代价：约 25 ms 的滞后，在 3 m/s² 的加速度上限下最多约 0.075 m/s |
| 运动路点上每一步的速度偏差惩罚 | `denseVelPenalty: 10`、`denseVelCap: 1.5`：每个运动步扣 10 × min(\|v − v_g\| / max(\|v_g\|, 0.1), 1.5) | 每经过一个路点约得 100 分，约每 8.6 步一次（每步约 12 分）；快 20% 就多经过 20% 的路点，每步多得约 2.4 分；惩罚对此每步多扣 2 分，q_v 也会下降。用惩罚而不是像 Leo 那样每步给正奖励，是因为我们的目标会等工具，正奖励会鼓励拖延。放弃整段轨迹永远不划算（每个路点约扣 26 分，而经过它约得 100 分） |
| 预览后面的路点 | `previewOffsets: [3, 7]` → 新观测 `goal_preview`（30 维：当前路点之后第 3、7 个路点的 keypoint 和速度，超出部分用终点停点代替），策略和 critic 都有 | 只看下一个路点（level 0 下约 0.15 秒之后），策略看不到前面的转弯和停止。现在能看到第 1、3、7 个路点（约 0.15、0.4、1 秒之后） |

输入从 164/189 增加到 194/219；从 v3 开始时用零权重扩展，初始输出不变。

**新增诊断**（每行 `[trajectory]` 的末尾，以及 TensorBoard 中的 `traj/*`）
- `windows 1/3/5: v_perp a/b/c |dv| d/e/f`：同一批经过，分别用 1、3、5 步窗口的速度来评判。如果 v_perp 从 1 步到 5 步明显下降（比如 0.5 → 0.15），就证实了抖动的诊断；如果几乎不变，说明横向速度是真实的，需要别的办法。
- `cruise speed slope s corr r`：只取速度达到所在块峰值 90% 以上的经过，用沿路径的工具头速度对指令速度做回归。不同块的峰值速度不同（0.5–1 × v_max），所以这是**策略是否在用速度输入**的直接检验：跟着指令走，斜率接近 1；每段都按自己的节奏走，斜率接近 0。（在一个块内部，任何策略都会先加速再减速，所以只用巡航段。）
- `vel pen/step`：每个运动步的平均速度惩罚。

**正式训练前先在 MIG 上试跑。** 一次 A100 训练要排队一天，所以 v3.1 先在 MIG 上跑约 1 小时：`slurm/7_pilot_traj_mig.sbatch`，768 个环境，2000 epoch，从 v3 的 checkpoint 开始。开头几行来自 critic warmup（actor 冻结），所以测的是 v3 本身的策略在新诊断下的表现，可以作为基线。

是否提交 A100 的标准，看试跑最后三分之一（阈值是经验判断，不是调出来的）：
- cruise speed slope 明显高于 warmup 时的基线，且 ≥ 约 0.6，corr ≥ 约 0.6（在用速度输入）；
- v_par 在约 0.9–1.1 之间（没有越走越快）；
- 路点成功率超过 0.5，课程至少升两级；
- 静态成功率 ≥ 约 0.85；
- vel pen/step 在下降。

如果斜率一直停在基线，说明策略没有用速度输入，A100 训练应该等重新设计之后再跑。如果都通过，A100 训练可以直接从试跑的最后一个 checkpoint 开始（输入维度相同）。

```bash
sbatch --export=ALL,NAME=18_traj31_pilot,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```

**试跑基线（作业 24318992，step 400 ≈ 第 25 个 epoch，critic warmup 刚结束，基本就是 v3 本身的策略）**

| | 数值 |
|---|---|
| 1/3/5 步窗口的 v_perp | 0.46 / 0.44 / 0.38 |
| 1/3/5 步窗口的 \|dv\|/\|v_g\| | 0.74 / 0.70 / 0.64 |
| cruise speed slope / corr | −0.01 / −0.00（169 次经过） |
| v_par | 1.14 |
| vel pen/step | −7.39 |
| 路点成功率 / 静态成功率 | 0.53 / 0.97（课程升到了 0.05） |

- **抖动的诊断大体上是错的。** 如果是位置抖动，从 1 步窗口到 5 步窗口，v_perp 应该降到几分之一，实际只从 0.46 降到 0.38。横向速度大部分是真实的运动，时间尺度长于约 80 ms：工具头在路径两侧来回摆，可能来自工具姿态的晃动（工具头速度包含 ω × r）。这样看来，v3 里 0.48 的 fd_vs_analytic 差距，更可能是解析估计本身的误差（根速度是质心速度），而不是抖动。3 步窗口仍然能去掉高频部分，保留不变。
- **v3 完全没有用速度输入**：cruise speed slope 为 0。不管指令速度是多少，它每段都按自己的节奏走。这就是试跑要超过的基线。
- 速度惩罚比估计的大（每个运动步 −7.4，因为 |dv| 是 0.7 而不是约 0.3），而经过路点的奖励约为每步 12。放弃整段轨迹仍然不划算（每个路点惩罚约 64，奖励约 100），但余量变小了，需要留意放弃率。
- 修好日志之后，试跑以 `19_traj31_pilot` 的名字重新提交：之前单个 16 步窗口内的回归经常算不出来，TensorBoard 对每个 NaN 都打印一次警告。现在会累积到 300 次经过再计算。

**试跑 24319098（`20_traj31_pilot`）的前 1200 步（约 75 个 epoch），以及据此做的修改**

| step | 等级 | 臂速 | 路点成功率 | v_par | v_perp（平移 / 转动） | 经过时角速度 | toward-path | 匀速段斜率（相关系数） |
|---|---|---|---|---|---|---|---|---|
| 400 | 0.00 | ×1.50 | 0.53 | 1.14 | 0.44（0.32 / 0.30） | 1.83 rad/s | −0.09 | 0.28（0.14） |
| 800 | 0.05 | ×1.73 | 0.54 | 1.21 | 0.44（0.35 / 0.27） | 1.62 rad/s | −0.06 | 0.30（0.17） |
| 1200 | 0.10 | ×1.95 | 0.40 | 1.38 | 0.60（0.42 / 0.43） | 1.78 rad/s | −0.23 | 0.33（0.16） |

（之前那次试跑里单个窗口算出的 −0.01 是噪声；累积 350 次以上的经过后，起点策略的匀速段斜率约为 0.3，相关性很弱，约 0.15。）

1. **臂速倍数是一个移动的目标。** 它直接放大策略的动作，而且随等级上升（×1.5 → 1.73 → 1.95），所以每升一级，同样的动作就快约 15%。v_par 跟着上升（1.14 → 1.21 → 1.38）。v3 的"越走越快"（臂速 ×1.5 → 1.73 时，v_par 从 1.0 涨到 1.23）很大程度上也是这个原因。现在固定为 ×1.725，也就是 v3 训练时的值。这个速度够不够跑到最高速度（0.6 m/s），要等课程升到那里再检查：快速匀速段的工具头速度 / 目标速度之比会显示是否到顶。
2. **课程在什么都没学会之前就升级了。** level 0 的 epsV 是 0.6（再加上更平滑的窗口速度），未经训练的策略已经能通过 53% 的路点，所以约 50 个 epoch 内连升两级。现在 epsV 从 0.45 开始，只有速度跟踪真的变好了才会升级。
3. **一半的横向速度来自工具转动。** level 0 的轨迹完全不要求转动，但工具经过路点时以约 1.8 rad/s 的速度在转；平移和转动对 v_perp 的贡献差不多一样大。toward-path 接近 0 或为负，说明这不是往回修正路径。新增：根据相邻路点的姿态和速度算出每个路点的目标角速度（`waypoint_angular_velocity`），并加一个每步惩罚 `−denseOmegaPenalty · min(|ω − ω_g| · omegaLever / max(|v_g|, 0.1), 1.5)`，其中 denseOmegaPenalty 为 3，omegaLever 为 0.1 m（即 1 rad/s 的角速度误差，相当于 0.1 m/s 的工具头速度误差）。
4. 线速度惩罚从 10 降到 6，让两项惩罚加起来仍远小于经过路点的奖励（按试跑起点的误差：每个运动步约 −4.2 − 2.7 ≈ −7，奖励约 +12；每个路点约 60 对 100，放弃整段轨迹仍然不划算）。快 20% 仍然不划算：惩罚每步多扣 1.2，q_v 下降再少拿约 2.3，而多经过路点只多得 2.4。

**试跑 24319139（`21_traj31_pilot`）的前 1200 步。** 等级停在 0，臂速保持 ×1.73，符合预期。但没有任何改善：v_perp 从 0.46 升到 0.52，角速度约 1.8 rad/s，匀速段斜率约 0.27（相关系数约 0.13）；臂速已经固定，v_par 仍然是 1.22–1.27。按时间平均的工具头 / 目标速度只有 0.21 / 0.20（1.05），而经过路点时的 v_par 是 1.25。经过路点的样本是按速度加权的（工具头快时越过路点更频繁），所以经过时平均 1.25、按时间平均 1.05，说明速度波动很大（变异系数约 0.4）。

假设：**走走停停**。官方策略在接近每个目标时都会刹车（停留在某个位姿就需要这样），而当前路点（前方 3 cm）就是它的目标。所以它在每个路点前刹车，目标一前进又加速。这会产生和路点频率一致的速度振荡，晃动也随之而来。新增两项来检验：
- 诊断 `speed/goal by distance to wp far/mid/near`（离路点还有 > 2 cm、1–2 cm、< 1 cm），以及运动步上速度的变异系数。如果在每个路点前刹车，会表现为 far > mid > near，并且变异系数很大；
- 选项 `goalLeadWaypoints`：运动时，展示给策略的目标位姿（官方的目标观测和 keypoint 奖励）放在前方若干个路点处；判定经过、成功和速度项仍然用当前路点。这个提前量是固定的，不随速度变化：如果随速度变化，就等于把指令速度编码进了位姿目标（类似 Leo 的 pose-chain 基线），而项目要回答的是显式的速度输入有没有帮助。
两个试跑同时进行：提前 0 个路点（只加诊断）和提前 2 个路点（6 cm）。提前量对官方策略行为的影响，在训练开始之前的头几行就能看到。

**确定性运行（不训练，`--play`，`slurm/8_play_traj_mig.sbatch`）排除了探索噪声。**

| | v3 确定性（作业 24319251） | 试跑第 250 epoch 确定性（24319254） | 训练日志（采样动作） |
|---|---|---|---|
| 速度变异系数 | 0.80–0.93 | 0.75–0.85 | 0.83–0.92 |
| 速度/目标，远 / 中 / 近 | 0.55–0.59 / 0.98 / 0.99–1.03 | 0.58–0.64 / 0.97–1.00 / 1.08–1.09 | 0.58–0.62 / 0.93–0.98 / 0.98–1.04 |
| 经过时角速度 | 1.44–1.53 rad/s | 1.47–1.72 rad/s | 1.67–1.90 rad/s |
| v_perp | 0.42–0.43 | 0.42–0.53 | 0.46–0.52 |
| 匀速段斜率（相关系数） | 0.14–0.25（0.06–0.10） | 0.00–0.15（0.00–0.08） | 约 0–0.3（约 0–0.15） |

- 策略**本身**的动作也是一冲一冲的：目标刚往前跳时慢（目标速度的 0.6 倍），快到下一个路点时达到全速。探索噪声只多带来一点转动。
- v3.1 训练 250 个 epoch，没有改变策略本身的行为。
- 解读：官方策略学的是"到达目标并停下"。它冲过路点后，才（滞后地）为刚到达的目标刹车，然后发现目标已经在前方 3 cm，又重新加速：每个路点一次冲刺（0.2 m/s 时约 7 Hz），晃动也随之而来。把目标放到前方 2 个路点（lead 2）只会让它更快、更糟，因为目标仍然在跳。

**选项 `goalSlide`（滑动目标）。** 运动时，展示给策略的目标（官方目标观测和 keypoint 奖励）沿路径连续滑动，始终在工具头前方一个路点间距：取路点 idx 和 idx + 1 之间、比例为 f = clamp(1 + along / ds, 0, 1) 的位姿（`sliding_goal_fraction`）。它永远到达不了，所以策略没有理由刹车；它也永远不跳：目标前进时，展示的位姿不变（idx 上的 f = 1 等于 idx + 1 上的 f = 0）。判定经过、成功和速度项仍然用当前路点；提前量（一个间距）不随指令速度变化。先用确定性运行（约 20 分钟）检查它对官方策略行为的影响，再决定要不要训练。

## 21. 官方 SimToolReal 的训练设置，以及它对速度目标意味着什么

来源：论文附录（arXiv 2602.16863v2）、`isaacgymenvs/cfg/task/SimToolReal.yaml`、`cfg/train/SimToolRealPPO.yaml` 和 `env.py`（`pre_physics_step`、`post_physics_step`）。

| | 官方设置 |
|---|---|
| 控制 | 60 Hz（仿真 120 Hz） |
| 手臂动作 | 在上一个关节目标上加增量，k = dofSpeedScale × dt = 1.5/60 = 0.025 rad/单位动作，再做 α_arm = 0.1 的指数平滑：target_t = target_{t−1} + α·k·a。所以手臂关节目标最多以 **α·k·60 = 0.15 rad/s** 移动（再乘以我们的臂速倍数） |
| 目标 | 第一个目标在工作空间内随机；之后是 0.1 m、90° 以内的增量目标；成功 = 在 ε 内停留 10 步（不要求连续）；ε 课程 7.5 cm → 1 cm |
| 部署 | 目标来自人类视频，**降采样到 3 Hz**，进入 2 cm 内就前进到下一个；没有任何时间要求 |
| 奖励 | keypoint 进度 200 × max(d* − d, 0)，成功奖励 1000，抬起，接近；手臂惩罚 0.03 × Σ\|q̇_arm\| |
| 扰动 | 对物体随机施加力（论文 5 N；配置 20 × 质量）和力矩（0.5 Nm；2 × 质量），每个环境在 [0.001, 0.1] 内抽一个每步概率；forceDecay 为 0，所以每次都是一步的冲击 |
| 延迟 / 噪声，**每一步重新抽样** | 动作延迟 0–3 步；观测延迟 0–3 步；物体位姿延迟 0–10 步（最多 167 ms），加 1 cm / 5° 噪声；关节速度噪声 0.1 rad/s |
| 策略 / RL | LSTM 1024 + MLP [1024, 1024, 512, 512]，非对称 critic，SAPG（6 个 4096 的块），24576 个环境，lr 1e-4，entropy 0.005，clip 0.1 |

这对我们的速度目标意味着：
1. **官方策略从来没被要求过速度。** 每个目标都是到达并停住；部署时的目标是 3 Hz，而且会等工具。按指令速度穿过路点，是一个全新的行为，而不是在原有能力上的微调。
2. **手臂有速度上限。** ×1.725 时关节目标最多约 0.26 rad/s；关节到工具头约 0.5–1 m，大致就是我们 level 0 目标速度的范围（0.18–0.35 m/s）。如果策略已经顶在这个上限，就没法跟随更快的指令（匀速段斜率约为 0），控制也接近"全开全关"。v1 把倍数一路提高到 ×6 正是为了这个；第 20 节把它固定在 ×1.725，是为了不让它随等级变化。
3. **每步都在变的随机化，在所有试跑和"确定性"运行里都是开着的**：对工具的随机冲击、每步重新抽样的随机动作延迟（相当于把执行的动作顺序打乱），以及每步随机延迟 0–10 步并带噪声的物体位姿。确定性运行只去掉了策略自身的采样噪声，所以第 20 节"一冲一冲是策略自己的行为"这个结论下得太早：这些环境端的因素，可能造成了大部分的速度波动、横向速度和约 1.5 rad/s 的转动。
4. 我们的 `goal_velocity` 观测用的是真实的工具头速度，而策略看到的工具位姿是延迟且带噪声的。这在仿真里没问题，但不能直接部署。

下一步的测试，都是 v3 checkpoint 的确定性运行（每个约 20 分钟，不训练），和作业 24319251（随机化开启，×1.725）对比：
- `NODR=1`：关掉每步的随机化。如果变异系数、角速度和 v_perp 大幅下降，说明之前的测量（以及惩罚）主要被随机化主导，而不是策略本身。
- `NODR=1 ARM=3.45`：再把手臂速度上限翻倍。新增诊断：手臂动作饱和比例（|a| > 0.95 的比例），以及慢速（目标 < 0.22 m/s）和快速（> 0.28 m/s）匀速段的工具头速度。如果只有在上限提高后，快速段的工具头速度才上得去，就说明是手臂上限限制了速度。

## 22. 确定性运行的结果，以及 v3.2

v3 checkpoint 在 level 0 的确定性运行（关随机化的两个运行约 7 分钟后显存不够挂掉，但已经打出了前几行；确定性运行脚本现在改用 384 个环境）：

| | 随机化开，×1.725（24319251） | 随机化关，×1.725（24319336） | 随机化关，×3.45（24319337） |
|---|---|---|---|
| v_perp | 0.42–0.43 | 0.22 | 0.27–0.29 |
| 经过时角速度 | 1.44–1.53 rad/s | 0.84–0.98 | 0.99–1.01 |
| \|dv\|/\|v_g\| | 0.71–0.74 | 0.50–0.52 | 0.61–0.67 |
| 路点成功率（epsV 0.45） | 0.38 | 0.56–0.57 | 0.43–0.50 |
| 速度变异系数 | 0.80–0.93 | 0.63–0.74 | 0.59–0.63 |
| 速度/目标，远 / 中 / 近 | 0.57 / 0.98 / 1.0 | 0.71–0.78 / 0.98–0.99 / 0.85–0.89 | 0.87–0.89 / 1.26–1.28 / 1.29–1.33 |
| 手臂动作 \|a\| / > 0.95 的比例 | – | 0.88 / 0.78 | 0.90 / 0.81–0.82 |
| 匀速段 目标 → 实际，慢 / 快 | – | 0.20 → 0.20–0.22 / 0.31 → 0.25 | 0.20 → 0.27–0.28 / 0.30–0.31 → 0.30–0.33 |
| 匀速段斜率（相关系数） | 0.14–0.25（0.06–0.10） | 0.19–0.20（0.11） | 0.39–0.59（0.23–0.35） |

1. **每步随机化造成了约一半的横向速度和转动**（v_perp 0.42 → 0.22，角速度 1.5 → 0.9 rad/s），以及三分之一的速度误差。v3.1 的惩罚大部分是在为随机冲击和被打乱的延迟动作买单，这些策略无法改变，所以学不动是合理的。
2. **手臂上限卡住了速度。** ×1.725 时，快速匀速段（0.31 m/s）只能到 0.25；×3.45 时能达到。仅仅提高上限、还没训练，匀速段斜率就翻了一倍（0.2 → 0.4–0.6）。
3. **官方策略运动时约 80% 的时间把手臂动作打满**（|a| > 0.95），两种上限下都是这样：手臂允许多快它就走多快，所以速度由上限决定，而不是由指令决定。上限提高后，慢速目标会被超过（0.20 → 0.27）。要跟随指令速度，就必须离开饱和状态，这正是微调要教会的能力，而速度惩罚奖励的就是这一点。
4. 关掉随机化后，每个路点一次的节奏变弱了，但仍然存在（目标刚前进时更慢），速度变异系数仍约 0.6。滑动目标（第 20 节）针对的就是这一部分。

**v3.2**（从 v3 checkpoint 开始）：
- 微调时关闭每步随机化（`--no-step-randomization`，`NODR=1`），和官方评估的条件一致。代价是：微调后的策略失去了这部分仿真到真机的鲁棒性训练；等速度跟踪学会了，可以再加回来；
- 臂速倍数固定为 ×3.45（`armSpeedMult: [3.45, 3.45]`；level 0 的速度需要这个余量；到更高等级时够不够再检查）；
- epsV 从 0.35 开始，只有当速度跟踪比未训练策略的约 50% 更好时，课程才会升级；
- 两个试跑同时进行：不用和使用滑动目标（`goalSlide`）。

是否上 A100 的标准同第 20 节，现在重点看：匀速段斜率（起点约 0.4–0.6）、饱和比例（起点约 0.8；要跟随指令必须降下来）、速度变异系数，以及 |dv|。

## 23. v4：按时间推进的参考轨迹（`--task timed`，`SimToolRealTrajectoryTimed`）

**为什么改。** v3.2 的两个试跑（`31_traj32_pilot`、`32_traj32_pilot_slide`；随机化关闭，×3.45）训练了 1300 个 epoch，策略变得**更快**，而不是更准：v_par 1.43 → 1.63，慢速匀速段 0.20 → 0.32 m/s，|dv| 0.68 → 0.88，路点成功率 0.28 → 0.18。按事件推进时，越早到达每个路点，后面所有的奖励就来得越早（经过奖励、终点停留的奖励和成功、下一个块），折扣又偏好更早的奖励，而运动步数越少，被惩罚的步数也越少。速度惩罚抵不过这些。这正是官方任务的逻辑（尽快到达每个目标），官方策略本身也带着这个习惯。

**改了什么**（只改运动块里的运动部分；块的结构、串联、采样器、停留目标、课程类、窗口速度、×3.45 臂速、关闭每步随机化都不变）：

| | 按事件推进（v3–v3.2） | 按时间推进（v4） |
|---|---|---|
| 目标什么时候前进 | 工具到达 / 越过路点时 | 按时钟：参考点按采样器自己的时间表前进，不管工具在哪 |
| 展示给策略的目标 | 当前路点的位姿 | 此刻参考点的位姿 |
| goal_lookahead / goal_preview | 前方第 1 / 3 / 7 个路点 | 0.1 / 0.25 / 0.5 秒后的参考点（`previewSteps: [6, 15, 30]`） |
| 运动中的奖励 | 每次经过给奖励（+ v3.1 的惩罚） | 每一步：wPos exp(−d/σ_pos) + wVel exp(−\|v − v_ref\|/(σ_v max(\|v_ref\|, 0.1)))，最多 5 + 5 |
| 官方 keypoint 进度奖励 | 开 | 运动中关闭（参考点在动） |
| 运动部分何时结束 | 经过最后一个路点 | 到达预定的结束时间；然后是终点（官方停留） |
| 工具落后 | 目标等它 | 偏离参考点超过 15 cm（keypoint 距离）= 跟丢：目标跳到终点，但终点在预定结束时间之前不能完成 |
| 抢跑 | 后面的奖励来得更早 | 没有任何好处：块的时长不变，只会降低跟踪奖励 |
| 拖延 | 只损失速度奖励 | 降低跟踪奖励；落后 15 cm 就跟丢 |

细节和理由：
- **时间表**（`waypoint_times`）：从块开始时的静止状态起，第 k 个路点的时间为 Σ Δs / mean(v_{k−1}, v_k)。匀加速时这是精确的，也就是采样器的速度曲线本身隐含的时间。
- **路点之间的参考点**（`interpolate_reference`）：工具头沿三次 Hermite 曲线经过各路点，以路点速度为切线，所以参考点的位置和参考速度来自同一条曲线（CPU 测试：|d(head)/dt − v_ref| / |v_ref| 在 level 0 为 0.1%，level 1 为 0.3%；线性插值时差 22%）。姿态按已走距离的比例做 slerp；工具原点由参考点的工具头位置和姿态反推。
- **速度项**：窗口速度（3 步）和窗口中点时刻的参考速度比较，所以窗口带来的 25 ms 滞后不会被算成误差。
- **跟丢不可能划算**：跟丢后剩下的预定步数，在课程统计里都算跟踪失败，也拿不到任何奖励；它的终点要等到预定结束时间才开始计数。
- **每个目标的计时器**（官方每个目标最多 600 步）：参考点每经过一个路点就重新开始，就像到达了一个目标。level 0 的块平均 1.5 秒（最长 5.2 秒），level 1 平均 3.4 秒（最长约 14 秒）。
- **课程**：依据预定运动步的跟踪成功率（keypoint 距离 ≤ epsKp，且 |v − v_ref| < epsV × max(|v_ref|, 0.1)），每 10 万步判断一次；≥ 0.5 且满足静态保护时升级。跟踪参数范围（`trajectory.yaml` 中的 `timed:`）：σ_pos 5 → 1 cm，σ_v 0.5 → 0.15（Leo 用 0.5），epsKp 6 → 1 cm，epsV 0.4 → 0.15。
- **level 0 的速度上限改为 0.3 m/s**（原来 0.35）：×3.45 时手臂最快约 0.33 m/s（第 22 节），比手臂还快的按时间参考轨迹是跟不上的。
- 输入维度和 v3.1 相同（194 / 219），所以 v3 checkpoint 的扩展方式不变；goal_lookahead 和 goal_preview 的含义变了（从"前方几个路点"变成"之后几个时刻"）。

**和项目问题的关系。** 这只是我们模型的训练方式；项目的对比仍然是官方 SimToolReal 策略（位姿目标，一个接一个到达，和它的论文一致）对我们的模型，在同样的接触任务上比较。用同样的按时间目标训练一个只看位姿的策略，是可选的消融实验（第 19 节暂缓的对照训练）。

**已知的未决问题：更高等级的速度范围。** 课程会把 v_max 提高到 0.6 m/s，但 ×3.45 时官方策略（它把手臂动作打满）只能到约 0.33 m/s。要到 0.6 m/s 大约需要 ×7。是提高倍数（和官方策略训练条件差别更大），还是限制速度范围，等试跑证明 level 0 能跟住之后再决定。

**新的日志行**（`[trajectory] step ... (timed)`）：跟踪成功率、跟丢率、到参考点的 keypoint 距离 d、q_pos、q_v、|dv|/|v_ref|、v_par / v_perp（相对参考速度和方向）、lag（沿参考方向，+ 表示超前）和侧向偏差、工具头 / 参考速度、速度变异系数、手臂动作饱和比例、角速度、横向速度的平移 / 转动部分、匀速段斜率和慢 / 快匀速段速度、静态成功率、块（开始 / 完成 / 失败 / 串联 / 不可行）、运动步占比、每个运动步的跟踪奖励。

**试跑**（MIG，从 v3 checkpoint 开始，关闭随机化）：
```bash
sbatch --export=ALL,NAME=33_timed_pilot,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth,NODR=1 \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```
看什么：开头几行（critic warmup）是起点。在学的表现是：跟踪成功率和 q_v 上升，|dv| 下降、v_par 趋向 1，lag 缩小，慢速匀速段速度接近 0.2，饱和比例下降，匀速段斜率上升，跟丢率保持在低水平。如果跟踪成功率一开始就 ≥ 0.5，课程会在没学会之前就升级，那就要收紧 epsV。

## 24. Smoke test 第 1 步（v3 在按时间推进任务中的确定性运行）以及据此做的修改

所有运行：v3 checkpoint，不训练，确定性动作，关闭每步随机化，384 个环境。确定性运行模式有显存泄漏，约 13 分钟后会因显存不足停止，但那时已经打出约 22 行日志，不影响判断。

| | level 0，×3.45（24319653） | level 0.5，×3.45（24319755） | level 0.5，×6（24319756） | level 0，×6（24319757） |
|---|---|---|---|---|
| 跟踪成功率 | 0.67–0.76 | 0.35–0.40 | 0.16–0.18 | 0.38–0.41 |
| 跟丢率 | 0–0.06 | 0–0.13 | 0.11–0.25 | 0–0.03 |
| 到参考点的距离 d | 1.1–1.2 cm | 1.9–2.2 cm | 1.9–2.1 cm | 1.1–1.3 cm |
| \|dv\|/\|v_ref\| | 0.32–0.40 | 0.40–0.50 | 0.59–0.65 | 0.55–0.61 |
| v_perp | 0.24–0.30 | 0.30–0.39 | 0.44–0.50 | 0.43–0.46 |
| lag / 侧向偏差 | 约 0 / 0.6 cm | −0.3 到 −0.4 / 0.8 cm | −0.1 到 −0.2 / 0.9 cm | 约 0 / 0.6–0.7 cm |
| 速度变异系数 | 0.70–0.85 | 0.94–1.04 | 1.10–1.30 | 0.85–1.13 |
| 角速度 | 0.70–0.78 rad/s | 0.95–1.10 | 1.14–1.37 | 0.89–1.01 |
| 匀速段斜率（相关系数） | 0.85–1.05（0.58–0.73） | 0.66–0.81（0.45–0.61） | 0.82–1.03（0.38–0.55） | 0.94–1.05（0.42–0.50） |
| 快速匀速段 参考 → 实际 | 0.28 → 0.17–0.27 | 0.34–0.36 → 0.28–0.30 | 0.34–0.36 → 0.31–0.34 | 0.28–0.29 → 0.27–0.33 |
| 静态成功率 | 0.95–0.97 | 0.91–0.97 | 0.87–0.93 | 0.91–0.97 |
| 运动步占比 | 0.44–0.50 | 0.53–0.57 | 0.53–0.55 | 0.46–0.49 |

1. **按时间推进的设计是可行的**：块能正常开始和结束，工具离参考点约 1–2 cm，几乎没有落后，几乎不会跟丢，停留目标不受影响。
2. **在低速、平滑的路径上，只要位姿目标在动，速度自然就对上了**：未训练的策略只是追着移动的目标走（匀速段斜率约为 1，而按事件推进时只有约 0.1–0.3）。这和项目的出发点一致：SimToolReal 在低速任务上表现很好，缺的是急加速、急减速，以及接触时的速度变化（比如锤钉子）。这些正是速度输入要补上的能力，训练和评估都必须包含它们。
3. **×6 比 ×3.45 差**，两个等级下都是（level 0.5 跟踪成功率 0.18 对 0.38，level 0 是 0.40 对 0.72；|dv|、v_perp、转动和跟丢都更大），最高速度只快了一点。策略把手臂动作打满，倍数越大，这种全开全关的控制就越粗糙。**决定：臂速保持 ×3.45**，速度范围也止于这个手臂能达到的速度：`vMax: [0.3, 0.4]`（原来到 0.6）。
4. level 0 跟踪成功率 0.67–0.76，说明 level 0 对按时间推进的任务来说已经很容易；这次课程升级是合理的（跟踪确实很好，和第 20 节的情况不同）。

**训练中的急加速和急减速。** 之前 `aMax` 固定为 3 m/s²，速度曲线的升降段占路径的 15–60%，训练轨迹里几乎没有急变化（每个块最大减速度的中位数：level 0 为 0.6 m/s²，level 1 为 0.9；逐步统计的 90% 分位约 1 m/s²）。修改（都在 `trajectory.yaml`，范围从 level 0 到 level 1）：
- `aMax: [3.0, 6.0]` m/s²（沿路径）；
- `abruptFrac: [0.0, 0.5]`：按这个比例（加速段和减速段分别抽取）把升降段缩到 aMax 允许的最短（类似击打的起动和急停），对应 `TrajParams.abrupt_frac`；
- `rampUpMin` / `rampDownMin: [0.15, 0.05]`：普通升降段的最短长度，占路径的比例；
- `spacing: 0.0075` m，`kMax: 192`（原来 0.03 / 48）：路点间距会把实际能实现的加速度限制在约 v² / (2 spacing)。间距 3 cm 时，即使最短的升降段也只能到约 2.4 m/s²；0.75 cm 时能到 4.1 m/s²（全部急变时每个块最大减速度的中位数）。现在 level 1 的参考加速度逐步统计 99% 分位为 3.7 m/s²；参考轨迹的一致性仍然很好（|d(head)/dt − v_ref| / |v_ref| 为 0.9%）。

**新增诊断**（日志行末尾）：`a_max`，以及按参考速度曲线阶段统计的跟踪情况：加速（沿路径 a_ref > 1 m/s²）、匀速、减速（a_ref < −1）三段各自占运动步的比例、|v − v_ref|（m/s）和 lag（cm）。这直接衡量项目最关心的问题：策略能不能跟上急剧的速度变化。

训练中没有处理的：接触。锤钉子时是钉子把工具停下来，不是策略在刹车。所以评估时击打任务的参考轨迹必须让速度穿过接触点（有随动），而不是在接触点停下。

**下一步：smoke test 第 2 步**（MIG）：
```bash
CK=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth
# 用新奖励训练（300 个 epoch，从 level 0 开始往上）
sbatch --export=ALL,NAME=39_timed_smoke,CKPT=$CK,NODR=1,EPOCHS=300 finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# level 1（含急变升降段）的起点：是否可行（跟丢率），以及训练前策略在加速 / 减速阶段落后多少
sbatch --export=ALL,NAME=40_play_timed_L1,CKPT=$CK,NODR=1,LEVEL=1.0 finetune_velocity/slurm/8_play_traj_mig.sbatch
```

## 25. Smoke test 第 2–3 步：动作饱和、bounds loss 修复、两个工具问题的修复，以及 v4 正式训练

所有运行的共同设置：从 v3 的模型开始（`runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth`），按时间推进的任务，关闭每步随机化（`NODR=1`），手臂 ×3.45。确定性运行固定在 level 1，384 个环境；表中数字是一次运行里所有 `[trajectory]` 行的平均（每行只统计约 20 条轨迹，单行噪声很大）。

**第 2 步**（作业 24320534，300 个 epoch，从 level 0 开始）：没有抢跑（v_par 0.48 → 0.46，基本不变），但有缓慢漂移：旋转（omega）1.03 → 1.24 rad/s，每步跟踪奖励 5.95 → 5.66，静止成功率 0.96 → 0.91。

**第 3 步试跑 `41_timed_pilot_L05`**（作业 24320709，`initLevel=0.5`，官方 `bounds_loss_coef` 1e-4）：课程等级从 0.5 降到 0.25，训练中的跟踪成功率一直是 0.21。TensorBoard：`bounds_loss` 一直在 60 左右（手臂动作的均值大约在 ±4，远超 ±1 的截断范围），运动时手臂动作饱和率 0.70，熵一直是 48.9（每一维的探索噪声 σ ≈ 1.3，比整个动作范围还宽）。

**bounds loss 修复，试跑 `43_timed_pilot_bounds`**（作业 24320768，和 41 相同，另加 `train.params.config.bounds_loss_coef=0.01`）：`bounds_loss` 从 92 降到 2，训练中的饱和率从 0.70 降到 0.57。训练统计变差了（跟踪成功率 0.16，课程等级 0.5 → 0），这是预料之中的：动作均值回到 ±1 附近后，σ ≈ 1.3 的采样噪声会让很多动作变号，随机采样的轨迹就更乱。确定性运行可以把这个影响和模型本身区分开：

| level 1，确定性运行 | 训练前（24320651） | 41 ep 250（24320771） | 43 ep 250（24321037） | 43 ep 1000（24321275） |
|---|---|---|---|---|
| 丢失率 | 0.37 | 0.42 | 0.30 | 0.40 |
| 跟踪成功率 | 0.05–0.06 | 0.03 | 0.065 | 0.063 |
| 每个运动步的跟踪奖励 | 1.92–2.09 | 1.71 | 2.13 | 2.02 |
| 减速段 \|dv\|（m/s） | 0.125–0.163 | 0.165 | 0.143 | 0.148 |
| 静止成功率 | — | 0.90 | 0.88 | 0.84 |
| 手臂饱和率（确定性） | — | 0.71 | 0.28 | 0.26 |
| 失败 / 开始的块数 | — | 55 / 422 | 60 / 393 | 80 / 333 |

结论：
1. 默认的 bounds loss 太弱，手臂动作均值会漂到截断范围之外很远，训练 250 个 epoch 就让模型变差（41）。用 `bounds_loss_coef=0.01` 后不再变差（43 训练 1000 个 epoch 仍在训练前的水平），确定性的手臂动作也不再“全开或全关”（饱和率 0.71 → 0.28），这是学会速度控制的前提。
2. 43 从第 250 到第 1000 epoch 也没有进步。1 小时的试跑（2000 个 epoch，约 2500 万帧）本来就看不出有没有学到：v1 要大约 6000 万帧成功率才提高 0.1。这种规模的试跑能发现“变差”，但发现不了“学到”。
3. `info/kl` 在正常值（0.008–0.05）和 1–5 之间跳。原因（rl_games 的 `augment_batch_for_mixed_expl`）：SAPG 会把其他 block 采集的数据换上当前 block 的编码来训练当前 block，但这些样本存的旧 μ / σ 来自采集数据的 block，所以日志里的 KL 包含了不同 block 之间本来的差别。自适应学习率一直在 1.5e-5 到 2.5e-4 之间（大多是 3e-5 到 7.5e-5，基础值 5e-5），没有让训练停下来。官方训练也是同样的设置。

**工具问题的修复。**
- 确定性运行约 8000 步后显存不足：rl_games 的 player 每一步都把观测（在 GPU 上）追加到 `obs_buffer`，而它只在 `save_obs` 时才需要。现在只有 `save_obs` 时才保存（`rl_games/rl_games/common/player.py`）；显存稳定在约 2.5 GB，确定性运行能跑满 25 分钟（46 行统计，之前只有 22 行）。
- 作业到时间上限被终止时，Python 缓存的输出会丢失（确定性运行 24321142 跑了 25 分钟但日志里没有统计）：`_common.sh` 现在设置了 `PYTHONUNBUFFERED=1`。

**v4 正式训练，以及一个提前预警的长试跑。** 两者都用 43 的设置（v3 模型、`NODR=1`、`bounds_loss_coef=0.01`、课程从 level 0 开始）：
```bash
CK=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth
# 8 小时 MIG 长试跑（作业 24322601）：最多 16000 个 epoch（约 2 亿帧），每 250 个 epoch 存一次模型
sbatch --time=08:00:00 --export=ALL,NAME=47_timed_long_bounds,CKPT=$CK,NODR=1,EPOCHS=16000,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# A100 正式训练（作业 24322602）：24576 个环境，3500 个 epoch
sbatch --export=ALL,NAME=48_timed_a100_bounds,CKPT=$CK,NODR=1,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
```
A100 排队大约 24 小时，所以长试跑会先跑完。用它存下的模型在 level 1 上做确定性运行，和上表对比。如果跟踪变好（丢失率、跟踪成功率、跟踪奖励、减速段 |dv|），A100 就正常跑；如果变差或没变化，就在 A100 开始之前取消它。
还没有改的：手臂的探索噪声 σ（≈ 1.3）。如果长试跑没有变化，降低它是下一个候选方案；因为还没验证过，所以没有放进正式训练。

## 26. v4 正式训练（`48_timed_a100_bounds`）和 8 小时长试跑（`47_timed_long_bounds`）的结果

两个作业都按计划结束：A100（作业 24322602）用 4 小时 58 分钟跑完 3500 个 epoch；MIG 长试跑（作业 24322601）在 8 小时上限时停止，共 14786 个 epoch（每 250 个 epoch 存一次模型）。

**训练统计**（随机采样的动作；从开始到结束取 9 个点）：

| A100 训练 48 | 开始 | 结束 |
|---|---|---|
| 课程等级 | 0 | 0（从未变化） |
| 跟踪成功率 | 0.163 | 0.233（一路上升） |
| 每个运动步的跟踪奖励 | 4.82 | 5.15 |
| 减速段 \|dv\| | 0.141 m/s | 0.111 m/s |
| 运动时手臂饱和率 | 0.555 | 0.529 |
| 丢失率 | 0.055 | 0.049 |
| bounds_loss | 90 | 1.0 |

8 小时长试跑的变化方向相同，噪声更大（跟踪奖励 4.62 → 5.05，减速段 |dv| 0.127 → 0.116，课程也一直是 0）。用 `bounds_loss_coef=0.01` 后，模型不只是“不变差”，而是在稳定进步。

**最终模型的确定性运行**（`last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth`，384 个环境，关闭随机化，各跑 25 分钟）：

| | level 0：训练前（第 24 节） | level 0：训练 48（24326287） | level 1：训练前（24320651） | level 1：训练 48（24326286） |
|---|---|---|---|---|
| 跟踪成功率 | 0.67–0.76 | **0.80** | 0.05–0.06 | **0.116** |
| 丢失率 | 0–0.06 | 0.015 | 0.37 | 0.39 |
| 到参考位姿的距离 d | 1.1–1.2 cm | 1.43 cm | 2.7–2.9 cm | 3.04 cm |
| 每个运动步的跟踪奖励 | — | 6.94 | 1.92–2.09 | 2.31 |
| 加速 / 匀速 / 减速段 \|dv\|（m/s） | — | 0.051 / 0.034 / 0.050 | — / 0.066–0.086 / 0.125–0.163 | 0.079 / 0.071 / 0.140 |
| 手臂饱和率 | 约 0.8（第 22 节） | **0.075** | — | 0.21 |
| omega（rad/s） | 0.70–0.78 | 0.63 | — | 1.33 |
| 静止成功率 | 0.95–0.97 | 0.97 | — | 0.92 |
| 巡航斜率 | 0.85–1.05 | 0.86 | — | 0.69 |
| 失败 / 开始的块数 | — | 40 / 1368 | — | 95 / 818 |

（第 24 节 level 0 的基线是在加入急加速 / 急减速之前测的；但 level 0 本身在两种设置下都是 `aMax` 3、没有急变段，所以接近，不完全相同。）

结论：
1. **在训练用的难度上，模型学会了平稳的速度控制。** level 0 时 80% 的运动步都在跟踪范围内，各阶段速度误差只有 0.03–0.05 m/s，手臂也不再“全开或全关”（饱和率从约 0.8 降到 0.075）。静止目标不受影响（0.97）。
2. **它没有学会急加速和急减速。** 课程从未离开 level 0，所以急变段（`aMax` 6、`abruptFrac` 0.5、短斜坡）在训练中从没出现过。level 1 上跟踪成功率翻倍（0.06 → 0.12），跟踪奖励也上升了，但丢失率（0.39）和减速段误差（0.14 m/s，是匀速段的两倍）没有变化。而这正是项目要的能力。
3. **课程为什么卡住：** 升级看的是训练中的跟踪成功率（≥ 0.5），而它是用随机采样的动作测出来的。σ ≈ 1.3 时，随机采样的轨迹在 level 0 只能到约 0.2，同一个模型确定性运行却能到 0.80。这个门槛永远达不到（而且 0.2 恰好也是降级的门槛）。

## 27. v4.1：按时间推进的课程 + 每条轨迹单独抽取难度（`curriculum.mode: schedule`、`mixLevels`）

**为什么**（第 26 节）：原来的课程看训练中的跟踪成功率，而它是用随机采样的动作测的。σ ≈ 1.3 时它一直在 0.2 左右，同一个模型确定性运行却能到 0.80，所以等级从未离开 0，急加速 / 急减速在训练中从没出现过。延长训练也解决不了：熵（48.9）在 A100 的 3500 个 epoch 和长试跑的 14786 个 epoch 里都没变，噪声不会自己变小；按观察到的速度（每 3500 个 epoch +0.07），要到 0.5 还需约 13000 个 epoch，而升到 level 1 要升级 20 次，每次判定还会变严。

**改了什么**（只针对按时间推进的任务；`finetune_velocity/trajectory.yaml` 的 `curriculum`）：

| | v4（`mode: success`） | v4.1（`mode: schedule`，`mixLevels: true`） |
|---|---|---|
| 推进什么 | 所有轨迹共用一个等级，按训练中的跟踪成功率 ±0.05（≥ 0.5 升，< 0.2 降） | 一个上限 L_max，在 `rampSteps` 个控制步内（每个 epoch 16 步）从 `initLevel` 线性升到 1 |
| 刹车 | — | 每 `checkEvery`（160）步检查一次：这段时间的丢失率高于 `lostBrake`（0.25；v4 训练中约 0.05），或静止成功率低于 `staticGuard`（0.5），这段时间 L_max 就不前进 |
| 每条轨迹的难度 | 全局等级 | 每条轨迹单独抽取，在 [0, L_max] 内均匀分布，按 `levelGrid`（0.1）取整 |
| 难度决定什么 | — | 轨迹的形状（速度、`aMax`、急变段、弯曲、圆弧、段数）**和**它的跟踪容差（`sigmaPos`、`sigmaV`、`epsKp`、`epsV`），所以难度为 u 的轨迹和固定在 u 的评估是同一个任务 |
| 评估（`fixedLevel`） | 固定等级 | 不变：关闭混合和时间表，所有轨迹都在固定等级 |

为什么混合而不是整体升级：训练里一直保留简单的轨迹（不会忘掉 level 0 学会的东西），同时出现困难的轨迹；L_max = 1 时约 45% 的轨迹难度 ≥ 0.6（u ≥ 0.55 取整后 ≥ 0.6）。为什么用丢失率做刹车：丢失率虽然也是随机动作下的统计，但跟踪正常时它一直很低（v4 训练中约 0.05），不像跟踪成功率那样被探索噪声主导；如果困难轨迹对模型来说做不到，它会让时间表停下来。探索噪声 σ 不变（一次只改一处）。

**代码。** `velocity_goals.ScheduledCurriculum`（时间表和刹车）、`trajectory_goals.draw_block_levels`、`SimToolRealTrajectory._traj_params_at(level)`；`SimToolRealTrajectoryTimed` 里：每个环境的 `traj_block_level`，同一难度的轨迹一起采样（`_sample_blocks`），每个环境各自的容差（`_range_at`）。测试：`test_draw_block_levels`、`test_scheduled_curriculum`。

**新的日志项**（TensorBoard 和 `[trajectory]` 行的末尾）：`traj/level` 现在是 L_max；`traj/block_level_mean`、`traj/hard_block_frac`；困难轨迹（难度 ≥ `hardLevel`，0.6）单独统计：`traj/hard_track_success`（按它们的运动步）、`traj/hard_lost_rate`、`traj/hard_dec_dv`（减速段的 |v − v_ref|）；`traj/sched_braked`（被刹车的次数）。L_max 每升 0.05 打印一行 `[trajectory] schedule: L_max ...`。

**Smoke test（MIG，1 小时）**：从 v4 正式训练的最终模型开始，把时间表缩短，让 L_max 在一半时间时升到 1（`rampSteps=16000`，约 1000 个 epoch）：
```bash
python finetune_velocity/tests/test_trajectories.py   # 先跑 CPU 测试
sbatch --export=ALL,NAME=50_sched_smoke,CKPT=runs/48_timed_a100_bounds/nn/last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth,NODR=1,EPOCHS=2000,EXTRA="train.params.config.bounds_loss_coef=0.01 task.env.trajectory.curriculum.rampSteps=16000" \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```
检查：启动时打印的时间表信息和 L_max 的上升；刹车很少或没有；L_max 升高时，丢失率和静止成功率（整体和困难轨迹）不崩；fps 接近 v4 的试跑（约 9k；最多 11 个难度要分开采样）。然后对它的最后一个模型在 level 0 和 level 1 做确定性运行，和第 26 节对比（level 0：跟踪成功率 0.80；level 1：0.116，减速段 |dv| 0.140 m/s）。1 小时太短，看不出困难轨迹上有没有学到；这次只确认机制正常、没有东西坏掉。通过后，A100 用默认的 `rampSteps: 22400`（3500 个 epoch 的 40%），从同一个模型开始。

### 27.1 Smoke test 结果（`50_sched_smoke`，作业 24326526）

机制：L_max 按时间表上升，约第 1000 个 epoch 到 1；之后轨迹的平均难度保持在 0.50（[0, 1] 内均匀）。刹车从未挡住上升；L_max = 1 时丢失率（0.235–0.238）接近 `lostBrake`，上升结束后有 18 段时间超过它（只计数，不影响什么）。速度：5548 fps，43 号试跑是 7192（−23%，原因是按难度分组调用采样器；A100 的批量更大，应能摊薄；按 −23% 算，3500 个 epoch 约 6.2 小时，在 8 小时上限内）。

训练统计，把 2000 个 epoch 平均分成 8 段：

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| L_max | 0.12 | 0.37 | 0.62 | 0.87 | 1 | 1 | 1 | 1 |
| 丢失率 | 0.045 | 0.081 | 0.135 | 0.191 | 0.235 | 0.237 | 0.238 | 0.237 |
| 困难轨迹丢失率 | 0.307 | 0.334 | 0.362 | 0.395 | 0.409 | 0.384 | 0.372 | 0.393 |
| 困难轨迹跟踪成功率 | 0.049 | 0.042 | 0.031 | 0.031 | 0.032 | 0.030 | 0.032 | 0.033 |
| 困难轨迹减速段 \|dv\|（m/s） | 0.154 | 0.157 | 0.158 | 0.161 | 0.162 | 0.164 | 0.165 | 0.161 |
| 静止成功率 | 0.919 | 0.901 | 0.886 | 0.879 | 0.871 | 0.866 | 0.858 | 0.863 |

整体指标在第 1–4 段下降，是因为任务变难；第 5–8 段任务不变，它们基本持平。困难轨迹还看不出学习（满难度混合只有约 1000 个 epoch、约 1200 万帧，本来就太短）。

最终模型（`last_50_sched_smoke_ep_2000_rew__12563.4_.pth`）的确定性运行，和训练 48 对比：

| | level 0：训练 48 | level 0：smoke（24326894） | level 1：训练 48 | level 1：smoke（24326893） |
|---|---|---|---|---|
| 跟踪成功率 | 0.801 | 0.776 | 0.116 | 0.101 |
| 丢失率 | 0.015 | 0.035 | 0.392 | 0.434 |
| d | 1.43 cm | 1.40 cm | 3.04 cm | 2.97 cm |
| 每个运动步的跟踪奖励 | 6.94 | 6.90 | 2.31 | 2.26 |
| 加速 / 匀速 / 减速段 \|dv\|（m/s） | 0.051 / 0.034 / 0.050 | 0.046 / 0.038 / 0.057 | 0.079 / 0.071 / 0.140 | 0.085 / 0.075 / 0.138 |
| 静止成功率 | 0.972 | 0.933 | 0.923 | 0.870 |
| 失败 / 开始的块数 | 40 / 1368（2.9%） | 70 / 1013（6.9%） | 95 / 818（11.6%） | 104 / 522（20%） |

level 0 的跟踪质量保住了（跟踪成功率 −0.025，速度误差相同）。稳健性在两个等级上都略差：静止成功率低 0.04–0.05，失败的块大约多了一倍（块失败指它还没完成，回合就结束了：物体掉落或目标超时）。这是换成更难的任务组合时的过渡，还是会一直存在的损失，只有更长的训练才能回答；A100 训练的中间模型会专门检查这一点。

## 28. v4.1 A100 训练（`52_v41_a100`，作业 24327001）的结果

从训练 48 的最终模型开始，使用第 27 节的设置（`rampSteps` 22400）。到 8 小时上限时停止，跑了 3500 个 epoch 中的 2785 个：**速度只有训练 48 的一半**（每小时 348 对 700 个 epoch；按难度分组调用采样器、轨迹更长更难，在 A100 上的代价远大于 MIG 上测到的 −23%）。L_max 在约第 1400 个 epoch 到 1，所以约 1400 个 epoch 是在满难度混合下训练的。刹车从未触发（丢失率 0.233–0.240 < 0.25）。

训练统计，第 5–8 段（L_max = 1，任务不再变化）：静止成功率 0.911 / 0.909 / 0.912 / 0.911（稳定，不像 smoke test 那样下降）；困难轨迹跟踪成功率 0.045 → 0.053（上升）；困难轨迹丢失率 0.379–0.385（持平）；困难轨迹减速段 |dv| 0.163 → 0.160 m/s（几乎持平）。

`last_52_v41_a100_ep_2250_rew_15055.737.pth`（存下的最新模型）的确定性运行：

| | level 0：训练 48 | level 0：smoke | level 0：v4.1 ep 2250（24330831） | level 1：训练 48 | level 1：smoke | level 1：v4.1 ep 2250（24330830） |
|---|---|---|---|---|---|---|
| 跟踪成功率 | 0.801 | 0.776 | 0.805 | 0.116 | 0.101 | 0.120 |
| 丢失率 | 0.015 | 0.035 | 0.017 | 0.392 | 0.434 | **0.369** |
| d | 1.43 cm | 1.40 cm | **1.28 cm** | 3.04 cm | 2.97 cm | **2.71 cm** |
| 每个运动步的跟踪奖励 | 6.94 | 6.90 | 7.06 | 2.31 | 2.26 | **2.46** |
| 加速 / 匀速 / 减速段 \|dv\|（m/s） | 0.051 / 0.034 / 0.050 | 0.046 / 0.038 / 0.057 | 0.044 / 0.034 / 0.052 | 0.079 / 0.071 / 0.140 | 0.085 / 0.075 / 0.138 | 0.072 / 0.072 / **0.139** |
| 静止成功率 | 0.972 | 0.933 | 0.962 | 0.923 | 0.870 | 0.934 |
| 失败的块 | 2.9% | 6.9% | 3.9% | 11.6% | 20% | 10.1% |

结论：
1. smoke test 里稳健性的下降是过渡期现象：训练更久之后，两个等级的静止成功率和失败率都回到训练 48 附近，level 0 的跟踪质量持平或略好（d 1.43 → 1.28 cm）。
2. level 1 有小幅进步：丢失率 0.39 → 0.37，d 3.04 → 2.71 cm，跟踪奖励 +6%。
3. **减速段误差没有变化**（0.140 → 0.139 m/s，仍是匀速段的两倍）。项目要的这项能力还是没学到。
4. 一个可能的原因：减速步只占运动步的约 3%（每份确定性运行日志里的 `accel/steady/decel share` 都是 0.03 / 0.94 / 0.03），所以减速段的跟踪误差只占跟踪奖励的约 3%。混入困难轨迹让急变段进入了训练，但每条轨迹的大部分时间仍在匀速巡航。

## 29. Isaac Gym 中的施力任务评估（设计；实现和运行见 29.1–29.3）

**为什么。** 项目要回答的是：速度信息能不能让模型在施力任务上表现更好。到目前为止，各个版本都是用跟踪统计来评判的（例如减速段误差）；这个评估直接测施力任务，在继续改训练之前，先测官方 SimToolReal 模型、v4 和 v4.1。

**任务来源。** Leo 的 `pose-velocity` 仓库（`tasks.py`、`TaskCfg`）：plate、nail、sweep、slice、slice_tomato、flick，用的是 MuJoCo、UR5e + LEAP 手，工具焊在手掌上；目标力在每个回合用 IK 参考跟随器从保存的模拟状态反复试跑来标定。这些都不能直接搬过来（机器人和模拟器不同，工具要真的抓起来，Isaac Gym 也不能保存 / 恢复模拟状态），所以只保留任务定义，环境、测量和标定都在这里重写。

**底座。** DexToolBench 的 Isaac Gym 评估框架（`dextoolbench/eval_isaacgym.py`）：真实的锤子模型（`claw_hammer`、`mallet_hammer`），工具一开始放在桌上，由策略抓起后再跟随目标。这和 SimToolReal 训练、部署时的条件一致，官方模型和 v2 都已经在上面跑过（第 18 节）。

**第一阶段：平板和钉钉子**（和锤钉子最直接相关）。擦拭之后再做；切面包、切番茄、翻蛋暂不计划（和施力的关系较弱，物理也最难）。

**每个回合。**
1. 锤子放在桌上，策略自己抓起并举起（不焊在手上）。
2. 生成一条击打参考轨迹（每个控制步的锤头位置、工具朝向、锤头速度）：抬起蓄力，沿圆弧挥下，最后一段以冲击速度 v* 匀速直线穿过接触点，短暂随挥，然后收回（几何参数参考 Leo 的：蓄力半径 0.35 m，直线段 8 cm）。
3. 平板，或装在木块里的钉子，放在接触点上。两者都是固定的物体，带力传感器，和桌子已有的力传感器（`withTableForceSensor`）做法一样。钉子可以被敲进去：一个靠关节摩擦力保持的滑动关节（和 Leo 的 80 N 摩擦一样），所以敲进去的深度就是一个直接的物理结果。
4. 每个模型按自己的方式接收这条轨迹（见下）；第一次接触后不久、工具掉落或超时时，回合结束。

**每个模型怎么接收指令。**
- 官方 SimToolReal 模型（只有位姿目标）：把轨迹取样成一串位姿目标，到达 1 cm 以内就换下一个（DexToolBench 的标准方式）。只认位姿的模型容易在最后一个目标，也就是接触位姿处停下来，所以再测一个变体：把最后一个目标放到表面以下 2 cm（让它“敲穿过去”）；两种都报告。
- v4 / v4.1：轨迹作为按时间推进的参考，带速度（按时间推进任务新增的“外部参考”模式；用这条轨迹代替随机采样的轨迹）。

**冲击速度 v\* 取 0.2–0.4 m/s**：v4.1 训练时最高到 0.4 m/s（手臂 ×3.45 时 `vMax` 为 [0.3, 0.4]）；更快的击打以后可以作为训练范围外的一组再加。

**指标**（每次击打；施力类指标是核心，因为项目研究的就是施力）：
- **冲量** J：接触后最初几步里平板 / 钉子受到的接触力之和（× 步长）。成功标准：|J − J\*| < 15% J\*（Leo 的力容差）；钉钉子还要求第一次接触时锤面中心在钉轴 1.2 cm 以内。
- **每个控制步的峰值接触力**（报告；限制见下）。
- **钉子敲进的深度。**
- 沿法向的接触速度与 v\* 的比较；击中位置；接触时的工具朝向；掉落；超时。

**目标冲量 J\*。** Leo 每个回合都用跟随器从保存的模拟状态试跑来标定目标力；Isaac Gym 不能保存 / 恢复状态，这只手臂也没有 IK 跟随器。所以改为：每个回合抽一个 v\*；所有模型的每次击打都记录（接触速度，J）；把所有击打合在一起拟合一条“冲量-速度”曲线（冲击的物理关系接近线性）；J\* = 拟合(v\*)。这条曲线反映的是锤子、握法和平板 / 钉子的性质，不属于某个模型，所以合在一起拟合不会偏向任何一方；同时报告每个模型单独的拟合，用来检查这一点。（以后可以再做一个脚本化的 IK 击打来标定。）

**限制：力的分辨率。** 模拟频率是 120 Hz（60 Hz 控制，2 个子步）：一步（8.3 毫秒）比 Leo 的整个冲击窗口（6 毫秒）还长，所以峰值力分辨不出来，并且会随步长变化。冲量（力 × 时间）对此不敏感得多，所以用它作为成功标准。

**评估模型之前的验证。**
1. 测量：把已知质量的方块以已知速度落到平板上，测得的冲量必须等于 m·Δv（检查 Isaac Gym 在有子步时如何报告接触力）。用已知的力推钉子，检查摩擦保持力。
2. 击打轨迹：不用机器人、直接让工具沿轨迹运动回放，确认接触点、法向和时间都在预期位置。
3. 正式评估前，先在 MIG 上用官方模型和 v4.1 在每个任务上各跑一小批。

### 29.1 测量验证（作业 24404593 及重跑；`force_eval/validate_measurement.py`）

不用机器人；物理设置和 SimToolReal 相同；让方块（关闭重力）以已知速度撞上去，以方块的动量变化 m·Δv 作为参考。

| 方法 | 结果 | 能用吗 |
|---|---|---|
| 固定平板 + 力传感器（和桌子的一样），冲量 = Σ F·dt | 与 m·Δv 的比值在 0.01–25 之间，只由速度决定（取决于碰撞落在一步里的哪个时刻），4 个子步时也一样 | 不能 |
| 净接触力 | 不收集接触信息时（SimToolReal 的设置）为 0；只收集最后一个子步时，要么是 0 要么是 2 倍 | 不能 |
| 钉子装在滑动关节上，用关节“摩擦”卡住 | 不管推力是摩擦值的 0.5 倍还是 3 倍，都滑到底 | 不能 |
| **测力台**：平板装在竖直的弹簧 + 阻尼上（滑动关节，位置驱动），支撑力由关节状态算出 | 冲量比值 **0.997–1.011**（K 900 N/m，平板 0.5 kg，临界阻尼；K 3600 时为 0.98–1.05），2 个和 4 个子步结果相同 | **能** |
| **用限力的速度驱动卡住钉子**（目标速度 0，阻尼 1e4，力上限 F_hold） | 推力小于 F_hold 时卡住（蠕动 ≤ 1 mm），大于时滑下，松开后停住；0.5 kg 的方块以 0.2/0.3/0.4 m/s 撞击：F_hold 5 N 时敲进 1.2/2.7/6.2 mm，20 N 时 0.02/0.46/1.24 mm，80 N 时敲不动 | **能** |

测力台的冲量：J = −K·Σx·Δt − C·(x_末 − x_初)。阻尼力的冲量恰好等于阻尼系数乘以位移，所以直接算出，不用采样；如果把阻尼力也按采样累加，比值是 0.78–1.30，因为阻尼力在撞击瞬间突然跳起，每秒 60 次的采样只能随机抓到其中一部分（用平板的连续时间模型复现了这一点）。测力台上的峰值力：最大压缩时的弹簧力 K·|x|（变化平滑，采样准确）。

对评估的影响：平板就是测力台（K 900 N/m）；钉子用同样的滑动关节和限力速度驱动，F_hold 按这里的击打能量来选（约 5–20 N；Leo 的 80 N 对应的是他更重、更快的击打），同时报告钉子敲进的深度和冲量。

### 29.2 击打轨迹和不用机器人的回放（`force_eval/strike.py`、`replay_strike.py`）

**几何**（来自模型和人类 swing_down 示范）：锤柄沿物体 x 轴，锤头在 +x 一端，锤头的 −y 端是锤面（示范里每次挥到最低点，物体 y 轴都朝上）。按时间推进任务跟踪的锤头点（`head_offset`）：claw (0.126, 0, 0)，mallet (0.207, 0, 0)；锤面中心 (0.126, −0.038, 0) 和 (0.207, −0.046, 0)。示范的挥锤最低点（claw 第 22/27/33 个目标，mallet 第 22/29 个）：锤面平均位置 (−0.221, 0.043, 0.603) 和 (−0.221, 0.032, 0.595)，作为默认击打点 P，测力台 / 钉子放在它下面；以及锤柄的平均水平方向，加上锤面正朝下，就得到击打朝向。（这些最低点比 DexToolBench 的钉子顶面高约 1 cm，水平方向偏了约 6 cm：示范并没有敲到钉子。）

**轨迹**（`make_strike`）：在起点停 1 秒（锤头抬起，绕锤面点向后倾斜 25°）；锤面沿竖直方向往下，以 3 m/s² 加速到 v\*，同时倾斜逐渐回到 0；接触前最后 6 cm 以 v\* 匀速、不转动；越过 P 2 cm 后减速。v\* = 0.3 m/s 时，起点在 P 上方 7.5 cm，第 1.30 秒接触。给只认位姿的模型的目标（`pose_goals`）：起点位姿，然后每隔约 3 cm 一个（取锤面和物体原点移动距离中较大的一个；DexToolBench 锤子任务的目标间隔约 4 cm），最后一个在接触位姿或越过它 2 cm。测试：`finetune_velocity/tests/test_strike.py`。（已在 29.3 中修改：去掉倾斜，击打是纯平移；位姿目标按锤子上任一点的最大移动量来取间隔。）

**回放**（MIG 作业，不用机器人）：每把锤子摆成击打朝向，放在 P 上方 1 cm，以 v\* 往下运动（自由运动，关闭重力）：

| 锤子 | 质量 | v\* | m·Δv | 测力台 J | 比值 | 测力台峰值力 | 第一次接触时的锤面 |
|---|---|---|---|---|---|---|---|
| claw | 0.048 kg | 0.2 / 0.3 / 0.4 | 0.0099 / 0.0149 / 0.0192 | 0.0099 / 0.0150 / 0.0192 | 1.005 / 1.004 / 0.998 | 0.10 / 0.15 / 0.20 N | 水平方向离 P ≤ 0.1 mm，高 1.1–1.3 mm |
| mallet | 0.333 kg | 0.2 / 0.3 / 0.4 | 0.0295 / 0.0504 / 0.0646 | 0.0299 / 0.0515 / 0.0646 | 1.014 / 1.022 / 1.001 | 0.42 / 0.61 / 0.83 N | 水平方向 ≤ 0.2 mm，高 1.6–1.7 mm |

钉子敲进的深度（mm），保持力 2 / 5 / 10 / 20 N：claw 在所有速度和保持力下都是 0；mallet 在 0.2 m/s 时 0.50 / 0 / 0 / 0，0.3 m/s 时 1.01 / 0.22 / 0 / 0，0.4 m/s 时 1.76 / 0.32 / 0.01 / 0.01。

结论：先碰到的是锤面，位置就在 P（1–2 mm 的高度差来自接触偏移量和检测到接触的那一步）；测力台对真实锤子的冲量测量误差在 2% 以内。claw 是 DexToolBench 套装里的 3D 打印玩具锤（48 g）：以这些速度自由撞击，冲量只有 0.01–0.02 N·s，保持力 2 N 的钉子也敲不动。mallet（333 g）的冲量约是它的 3 倍，保持力 2 N 时能把钉子敲进去（5 N 时只进一点）。机器人握着锤子时手臂还会往下推，所以策略击打时的冲量会比这些自由撞击的数字大。

### 29.3 评估运行：前几次运行发现的十个问题、修复，以及完整评估

`force_eval/run_strike_eval.py`（运行脚本）、`force_eval/strike_eval_lib.py`（目标、参考轨迹、指标；只用 numpy）、
`isaacgymenvs/tasks/simtoolreal/strike_eval_env.py`（两个评估任务类）、`force_eval/summarize_strike_eval.py`（表格和评分），作业 `slurm/11_strike_eval_mig.sbatch`。

**一个回合。** 和 DexToolBench 的评估一样（环境由 `eval_isaacgym.py` 自己的 `build_overrides` 构建：同样的桌子、起始位姿、噪声和扰动设置、成功规则——固定尺寸关键点 1.5 cm），另外在击打点 P 下面放测力装置，32 个环境。目标依次是：抬起位姿（DexToolBench swing_down 的第一个目标）→ 接近目标 → 起始位姿（锤面朝下，在 P 正上方 7–9 cm，随 v\* 变化）→ 击打。官方模型：沿击打路径的位姿目标，最后一个在接触位姿，或越过它 2 cm（`--beyond 0.02`）。v4 / v4.1：起始位姿是一段轨迹的起点，这段按时间推进的参考轨迹就是击打：以 3 m/s² 加速到 v\*，最后 6 cm 保持 v\*，越过 P 2 cm 后停下。每个回合 30 秒。

**前几次运行（到作业 24412251 为止）发现的问题和修复：**

| # | 问题 | 依据 | 修复 |
|---|---|---|---|
| 1 | 测力装置的关节让观测多了一维（141 对 140） | 第一步就报错 | `prev_action_targets` 只取机器人的 29 个关节（`env.py`；训练不受影响） |
| 2 | 16 cm 的平板碰到了放在桌上的锤子 | 100% 的环境在击打前就有接触 | 平板改成 10 cm；先到抬起目标 |
| 3 | 统计在每次运行到达第一个目标时就被截断：环境每到达一个目标就把 `progress_buf` 清零（每个目标单独计超时），而脚本把 `progress_buf` 下降当成回合结束 | 每次运行都是"到达目标数 0"、"离抬起目标差 1.5 cm"，进度行却显示已到达起始位姿；为此还跑了一个 6 个版本的排查作业 | 回合以第一次 `reset_buf` 为结束 |
| 4 | 从抬起位姿一步跳到起始位姿（相距 17 cm）：官方策略把锤头甩得很低，撞到平板边缘 | 50–75% 的环境在击打前就有接触，第一次接触时锤面离 P 8 cm、高度和平板一样 | 加接近目标：先上升 10 cm，再平移，再下降；相邻目标之间锤子上任一点的移动不超过 3 cm；整条路径（包括目标之间）离测力装置 ≥ 5 cm（用碰撞网格测试：最小 8.5 cm） |
| 5 | v4 / v4.1 根本不会开始击打：给了固定目标时，`SimToolRealVelocity` 会关掉自己的目标逻辑（`vel_enabled` 为 False，本来是给 DexToolBench 用的），起始位姿就退回成普通目标 | 读代码发现（还没运行过） | 在评估类里重新打开 |
| 6 | DexToolBench 的固定目标到最后一个后会绕回第 0 个，并在最后一个目标后结束回合，所以在最后一个目标处接触时，冲量窗口可能包含重置 | 读代码发现 | 目标序号停在最后一个；到达它不结束回合 |
| 7 | 起始位姿让锤头向后倾斜 25°，并在加速段内把倾斜转回来：0.2 m/s 时只用 0.07 s（约 10 rad/s），锤头速度到 0.41 m/s | 离线检查参考轨迹 | 击打改成纯平移；锤头速度不超过 v\*（≤ 0.4 m/s，在 v4.1 的训练范围内） |
| 8 | 钉身（6.4 cm）在 P 下面会碰到桌面，桌子会挡住钉子 | 几何（P 比桌面高 6.5 cm） | 钉身只保留外观、不参与碰撞；锤子只会碰到钉帽 |
| 9 | 接触速度取自根状态的速度，它可能是质心的速度 | — | 用接触前一步锤面位置的差分（状态里的速度仍然记录） |
| 10 | 用 DexToolBench 自己的目标、在 DexToolBench 的环境里，我们的脚本 15 秒只到达 36 个目标中的 2–4 个，而 `eval_isaacgym.py` 报告 11.2 秒到达 100% | 排查作业 24412250（A–F 六个版本都是 36 个里到 2–6 个） | 读代码没有找到任何配置差别；现在脚本用 `eval_isaacgym.py` 的 `build_overrides` 构建环境，回合开始的方式也一样（一步零动作、重置策略、再一步零动作）；作业的 `CHECK=1` 步骤在 mallet swing_down 上分别运行两者并逐步比较（`trace_dtb.py`、`compare_traces.py`）：两者一致，击打的结果才算数 |

**每个环境的指标**（`strike_eval_lib.env_metrics`）：是否抬起、是否到达起始位姿（击打开始）、开始后是否接触、开始前是否接触、开始后是否掉落；第一次接触时：锤面的法向速度 v_c、锤面离 P 的距离、倾角；测力台冲量 J50 / J100 / J300（接触后 3 / 6 / 18 步）、峰值力（100 ms 内）、持续推力（0.2–0.5 s）；钉子在 50 ms、100 ms、0.5 s 时的深度。

**评分**（`summarize_strike_eval.py`）：每个策略的 v_c 是否跟随 v\*（v_c 对 v\* 的回归斜率：1 = 跟随，0 = 不管指令）和 |v_c − v\*| / v\* 的中位数；每种锤子和测力装置一条冲量–速度曲线 J100 = a·v_c + b，用所有策略的全部击打合在一起拟合；目标 J\*(v\*) = a·v\* + b；冲量在 J\* 的 15% 以内算成功（钉子：用 100 ms 时的深度对深度–速度曲线，并且锤面离钉子 1.2 cm 以内）。成功率分别按全部环境（没有击打算失败）和按击打次数计算。钉子按 100 ms 计分，因为超过 2 N 保持力的持续推力之后还会继续把钉子推进去。

**离线检查**（`python finetune_velocity/tests/test_strike.py`，7 个测试）：击打几何和速度；用碰撞网格检查接近路径的间距；接触时锤面是最先、最低接触的点，并且在平板上方；目标列表和按时间推进的参考轨迹；在一个构造的回合上检查指标（接触步、差分速度、冲量、击打前接触、接触前重置、按时间推进任务的开始）。

**运行**（三个 MIG 作业；官方模型带检查步骤和越过 2 cm 的版本）：
```bash
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02,CHECK=1 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval   # 三个都跑完后：表格和评分
```

### 29.4 第一次完整评估，以及测"敲"而不是"压"

**第一次完整评估**（作业 24412699–701，`evals/strike_eval`；每次运行 32 个环境，30 秒）。检查通过：DexToolBench 原版评估和我们的脚本在 mallet swing_down 上都到达 36/36 个目标，到达每个目标的步数几乎相同（130 / 132……），所以之前的 2–4/36 来自旧脚本的开头步骤或回合长度。所有运行里，每个环境都抓起了锤子、到达起始位姿并完成击打；击打前碰到测力装置的为 0。

接触速度 v_c（中位数，m/s）对比指令速度 v\*（测力台）：

| 模型 | claw 0.2 / 0.3 / 0.4 | mallet 0.2 / 0.3 / 0.4 | v_c 对 v\* 的斜率（claw / mallet） | \|v_c − v\*\| / v\* 中位数 |
|---|---|---|---|---|
| 官方 | 0.019 / 0.020 / 0.020 | 0.131 / 0.093 / 0.121 | −0.02 / −0.08 | 0.66–0.93 |
| 官方，最后一个目标在表面以下 2 cm | – | 0.118 / 0.144 / 0.185 | – / 0.33 | 0.51 |
| v4 | 0.196 / 0.307 / 0.370 | 0.227 / 0.311 / 0.340 | **0.94** / 0.59 | **0.06–0.11** |
| v4.1 | 0.143 / 0.243 / 0.322 | 0.216 / 0.246 / 0.311 | 0.91 / 0.43 | 0.17–0.21 |

按时间推进的模型能以指令速度撞上去（v4 比 v4.1 准）；官方模型不能：用 claw 时无论指令多少，它都以 0.02 m/s 把锤子放下去。100 ms 内的测力台冲量，v4（mallet 0.69 → 0.87 → 0.96 N·s）和 v4.1（0.38 → 0.53 → 0.62）随 v\* 增大，官方模型不增大（0.35 → 0.32 → 0.28）。

**这些数字没有测到的东西。** 冲量是 0.3–0.96 N·s，而 mallet 以 0.3 m/s 运动时自身的动量只有 0.05 N·s（自由撞击回放，29.2）：接触后模型一直在往下压（接触后 0.2–0.5 秒的持续压力：官方约 3 N、v4.1 约 10 N、v4 约 12 N，因为它们的参考轨迹停在表面以下 3.5 cm），100 ms 内压力占了大头。所以：
- 第一次评估的评分（用所有模型的击打拟合一条冲量–速度直线作为目标，冲量在 15% 以内算成功）没有意义：这条线混合了各模型的按压（mallet 的 R² 只有 0.44）；
- 保持力 2 N 的钉子是被压进去的（v4：100 ms 内 19–29 mm，0.5 秒时 30 mm，到了关节极限）；
- 按时间推进的模型在很多环境里击打后丢了锤子（测力台：v4 66–100%，v4.1 28–100%；官方 0，最后目标在表面以下 2 cm 的版本约 50%），很可能是在按压时丢的。

只把"越过表面 2 cm"统一起来解决不了这个问题：它仍然要求按压。真正的敲击是快速撞上去、被敲的东西挡住，之后不再按压。但参考轨迹也不能直接停在表面：按时间推进的模型能看到 0.1 / 0.25 / 0.5 秒之后的参考轨迹，会为了停在那里提前减速，也就是把锤子放上去（它们训练时跟随的参考轨迹都是平滑减速的）。所以参考轨迹仍然越过表面（和 Leo 的任务一样），而测量把"敲"和"压"分开：

1. **从锤子的运动看击打**（和测力装置、接触后的一切都无关）：接触速度 v_c 及其相对 v\* 的误差；**保持比例（kept）**：接触时还保留着接近过程（最后 5 cm）峰值速度的多少，敲击约为 1，减速后放上去则很小；接触时锤子的动量 m·v_c。
2. **测力台：撞击和按压分开**（`strike_eval_lib.impact_push_split`）：按压力 = 接触后 100–200 ms 的平均支撑力（此时平板对撞击的响应已经消失，时间常数 24 ms）；撞击冲量 = J100 减去"只有这个稳定按压力"在同样时段里的读数（弹簧项，加上把平板压到按压变形 x_ss 所需的阻尼项 C·|x_ss|）。用不带机器人的 `validate_split.py`（作业 12）检查：同一把锤子撞击时不加压力、在接触时加 5 N 或 12 N、或在 0.1 秒内逐渐加到 12 N，撞击冲量都应等于不加压力时的 J100。压力增加得慢时会多减一些，作业会给出多减了多少。
3. **钉子保持力 20 N**，大于模型的持续按压力（≤ 13 N）：光靠压推不动，和真钉子一样，只有撞击才可能敲进去。`validate_split.py` 同时给出 0.2–0.4 m/s 的撞击能敲动哪些保持力（锤子质量 ×1，以及 ×5 代表握着锤子时后面的手臂）。
4. **所有模型"越过表面"的深度相同**：按时间推进的参考轨迹现在从接触开始减速，停在表面以下 2 cm，和官方模型 `--beyond 0.02` 的最后一个目标同一位置（原来是 3.5–4.7 cm）。官方模型也跑最后目标在表面上的版本（`--beyond 0`）。
5. **评分**（`summarize_strike_eval.py`）：每个模型的 v_c 对 v\* 的斜率、速度误差和保持比例的中位数、保持比例 ≥ 0.8 的击打占比、撞击冲量（或钉子深度）对 v\* 的斜率、同一 v\* 下撞击冲量的离散程度（变异系数），以及在全部环境中"按指令速度击打"的比例（有击打、保持比例 ≥ 0.8、|v_c − v\*| ≤ 15% v\*；钉子还要求锤面离钉子 1.2 cm 以内）。合并拟合的评分已删除。每个环境还保存了接触前后测力装置和锤面的轨迹，以后要算别的指标不用重跑。

**局限。** 模型训练的最高速度是 0.4 m/s，真实敲钉子约 2–5 m/s。mallet 以 0.3 m/s 运动时能量约 0.015 J，和用 12 N 压 1 mm 做的功差不多，所以在这个速度范围里，敲和压在物理上很接近。因此最可信的证据是第 1 类指标：模型能不能以指令速度、不减速地撞上去。要测有力的敲击，需要提高训练速度（以后的训练改动）。

**运行**（四个作业可以一起提交；评估保存了轨迹，如果作业 12 显示撞击的算法需要调整，可以离线重算）：
```bash
sbatch finetune_velocity/slurm/12_force_split_mig.sbatch
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval2
```

### 29.5 第二次运行：撞击无法从测力装置读出；改由锤子判断接触

**第二次运行**（作业 24414844–46，`evals/strike_eval2`，包含 29.4 的修改）。发现：

1. **撞击 / 按压的拆分失败**：所有运行的"撞击冲量"都是负数（−0.03 到 −0.62 N·s）。手臂的按压力在头 0.1 秒内逐渐增加，从接触时刻起就减去稳定按压力，减掉的远多于按压实际贡献的部分。背后是一个物理事实：接触时锤子自身的动量 m·v_c 只有 0.001–0.015 N·s（claw）和 0.03–0.14 N·s（mallet），而接触后的按压在 100 ms 内带来 0.4–0.8 N·s。在 0.2–0.4 m/s 下，撞击只占任何测力装置读数的一小部分，60 Hz 采样的软测力台无法把它分出来。拆分方法以及检查它的无机器人作业（`validate_split.py`，作业 24414843，它还因为一个接触让平板移动不到 0.2 mm 阈值的情况而报错）都已删除。
2. **20 N 的钉子挡不住按压**：v4 在 0.5 秒内把它推进了 5–14 mm。顶在刚性物体上时跟踪误差一直很大，按时间推进的模型会用超过 20 N 的力去压（在会退让的测力台上则稳定在约 8 N）。
3. **测力装置几乎不动时，接触判断得太晚**：只有测力装置移动 0.2 mm 才算接触（测力台上相当于 0.18 N；钉子上要 20 N）。在钉子上，以及测力台上的轻接触（claw 锤、被放上去的锤子），要等到手臂用力压、锤子已经停下才判定接触：例如 v4 和 v4.1 在钉子上的"接触速度"只有 0.001–0.02 m/s（保持比例 0.0–0.06），而同样的模型在测力台上是 0.2–0.4 m/s。所以这次运行里钉子和 claw 的数据无效。

这次运行中有效的数据（重击能立刻压动平板：mallet 敲测力台）：

| 模型 | v\* = 0.2 / 0.3 / 0.4 时的接触速度 v_c | v_c 对 v\* 的斜率 | \|v_c − v\*\| / v\* 中位数 | m·v_c (N·s) | 按压力 (N) | 掉锤 |
|---|---|---|---|---|---|---|
| 官方 | 0.129 / 0.095 / 0.112 | −0.08 | 0.67 | 0.03–0.04 | 3.0–3.7 | 0 |
| 官方，最后目标在表面以下 2 cm | 0.124 / 0.156 / 0.176 | 0.29 | 0.48 | 0.04–0.06 | 5.5–6.2 | 0.41–0.50（接触后 9–11 秒） |
| v4 | 0.212 / 0.279 / 0.292 | 0.34 | 0.15 | 0.07–0.10 | 7.6–8.4 | 0–0.09 |
| v4.1 | 0.212 / 0.317 / 0.420 | **1.02** | **0.09** | 0.07–0.14 | 4.8–6.0 | 0 |

参考轨迹统一改成停在表面以下 2 cm 之后，v4.1 在整个速度范围内都以指令速度敲 mallet（误差 7–10%），v4 在约 0.29 m/s 饱和，官方模型无论指令多少都保持在约 0.1 m/s。第一次运行中看到的掉锤大多发生在击打很久之后（v4 claw：接触后约 2.1 秒；官方最后目标 2 cm 的版本：9–11 秒），不是击打本身造成的。

**第三次运行的修改：**
- **由锤子的几何判断接触**（`strike_eval_lib.env_metrics`）：开始击打后，锤子碰撞网格上位于被敲部位上方的任一顶点，或者锤面（按圆盘处理，用于比锤面小、落在网格边缘顶点之间的钉帽）离测力装置顶面 2 mm 以内，或者测力装置移动，都算接触开始；开始前就已经在接触的不算。接触速度取这之前一步的锤面速度。已用不移动测力装置的接触（测力台和钉子）测试过。
- **击打只按锤子的运动评分**：接触速度对比 v\*、保持比例、接触时的动量 m·v_c（表面把锤子挡停时，锤子本身给出的冲量）。按指令速度击打 = 有击打且 |v_c − v\*| ≤ 15% v\*（钉子还要锤面离钉子 1.2 cm 以内）。保持比例只报告、不作要求：v4.1 敲 mallet 时速度误差只有 7–10%，但保持比例只有 0.66–0.81，因为它往下时先超速，接触前再减到 v\*。
- **按压单独报告**：测力台接触后 100–200 ms 的按压力、J100；钉子深度（主要是压出来的）。
- 在这个速度范围里，项目能站得住的"力"指标是接触时锤子的动量（以及决定它的接触速度）。要在测力装置上测出撞击，击打速度需要比模型训练的 0.4 m/s 快好几倍。

**运行：**
```bash
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval3
```

### 29.6 第三次运行：结果

作业 24415029–31，`evals/strike_eval3`（由锤子的几何判断接触，29.5）；每次运行 32 个环境，共 33 次运行。所有运行的每个环境都抓起了锤子、到达起始位姿并完成击打；击打前碰到测力装置的为 0。

**接触速度 v_c**（中位数，m/s），v\* = 0.2 / 0.3 / 0.4，测力台：

| 模型 | claw | mallet |
|---|---|---|
| 官方 | 0.046 / 0.043 / 0.029 | 0.140 / 0.089 / 0.128 |
| 官方，最后目标在表面以下 2 cm | – | 0.110 / 0.161 / 0.191 |
| v4 | 0.194 / 0.303 / 0.340 | 0.217 / 0.282 / 0.292 |
| v4.1 | 0.152 / 0.246 / 0.311 | 0.227 / 0.321 / 0.436 |

（钉子运行的速度与此相差不超过 0.01 m/s。）

**按模型汇总**（三个速度合在一起）：

| 模型 | 锤子 | v_c 对 v\* 的斜率 | \|v_c − v\*\| / v\* 中位数 | 保持比例中位数 | 接触时动量 (N·s) | 按指令速度击打的比例 | 接触后按压力 (N) | 锤面离钉子 (cm) |
|---|---|---|---|---|---|---|---|---|
| 官方 | claw | −0.09 | 0.87 | 0.28 | 0.001–0.002 | 0.00 | 0.2 | – |
| 官方 | mallet | −0.12 | 0.65 | 0.64 | 0.03–0.05 | 0.04 | 3.0 | 0.7 |
| 官方，+2 cm | mallet | 0.46 | 0.47 | 0.84 | 0.04–0.06 | 0.02 | 5.9 | 0.4–0.6 |
| v4 | claw | 0.74 | **0.06** | 0.91 | 0.009–0.016 | **0.81** | 7.4 | – |
| v4 | mallet | 0.36 | 0.13 | 0.75 | 0.07–0.10 | 0.56 | 7.9 | 1.7–1.9 |
| v4.1 | claw | 0.79 | 0.21 | 0.70 | 0.007–0.015 | 0.08 | 3.8 | – |
| v4.1 | mallet | **0.95** | 0.10 | 0.77 | **0.08 → 0.11 → 0.15** | **0.69** | 5.4 | 1.6–1.8 |

（按指令速度击打：有击打且 |v_c − v\*| ≤ 15% v\*，测力台运行。）

**结论：**
1. **速度信息让击打速度变得可控。** 两个按时间推进的模型都能以指令速度撞上去（v4.1 用 mallet：斜率 0.95，误差 10%；v4 用 claw：斜率 0.74，误差 6%）；官方模型不管指令（斜率 −0.12 到 −0.09），用 mallet 时约 0.1 m/s、用 claw 时约 0.04 m/s 撞上去，也就是把锤子放上去。最后目标设在表面以下 2 cm 时它快一些（0.11–0.19 m/s，斜率 0.46），但仍只有指令速度的一半。
2. **接触时锤子的动量随指令变化**：v4.1 用 mallet 时 0.08 → 0.11 → 0.15 N·s，是官方模型（0.03–0.05）的 2–4 倍。在这个速度范围里，这是站得住的力相关指标（29.5）。
3. **v4 和 v4.1 的差别取决于锤子**：v4 跟踪轻的 claw 最好（误差 6%），但用 333 g 的 mallet 时在约 0.29 m/s 饱和；v4.1 用 mallet 时在整个范围内都跟得上，但用 claw 时慢约 20%。
4. **瞄准是按时间推进的模型的弱点**：它们的锤面落点离目标 1.6–1.9 cm，官方模型只有 0.4–0.7 cm。钉子上没有一次达到 Leo 的 1.2 cm 容差，所以它们在钉子上没有一次击打算准确。
5. **在 0.2–0.4 m/s 下，没有任何测力装置能显示撞击本身。** 任何一次击打后 100 ms 内，20 N 的钉子移动都不超过 0.1 mm；v4 之后把它压进去 3–6 mm（顶在刚性物体上时它的压力超过 20 N）。测力台在 100 ms 内的读数主要来自接触后的按压（v4 约 8 N、v4.1 约 5 N、官方约 3 N）。
6. **掉锤发生在击打很久之后**（v4 用 claw：72–97% 的环境，接触后约 2.2 秒；官方最后目标 2 cm 的版本：41–53%，接触后 9–11 秒）；v4.1 在测力台上几乎不掉锤。

**要测有力的敲击需要什么**：快好几倍的击打（训练速度超过 0.4 m/s，前提是手臂速度允许），以及接触时更准的瞄准（接近接触时加大位置误差的权重，或者在轨迹最后一段更看重位姿误差）。

## 30. v4 和 v4.1 的 DexToolBench 测试（普通工具使用有没有退化）

作业 24415132–33，`evals/ft_v4`、`evals/ft_v41`（24 组物体/任务 × 每组 10 个回合，和第 18 节相同；只有静止的位姿目标）。按时间推进的模型使用 `--fixed-level 1.0`，`run_dextoolbench_eval.py` 现在会对 `SimToolRealTrajectory*` 配置把它设到 `task.env.trajectory.curriculum` 上；它们的手臂在任何难度下都是 ×3.45，给定固定目标时所有目标都是普通静止目标（`vel_enabled` 关闭）。官方模型和 v2 用的是第 18 节的结果（评估代码相同；29.6 的一致性检查确认了评估环境没问题）。

| 类别 | 官方 | v2 | v4 | v4.1 |
|---|---|---|---|---|
| hammer | 98.7% | 100.0% | 100.0% | 100.0% |
| spatula | 93.6% | 86.3% | 83.0% | 79.7% |
| eraser | 88.4% | 100.0% | 100.0% | 100.0% |
| screwdriver | 89.2% | 94.0% | 91.5% | 98.7% |
| marker | 100.0% | 95.6% | 100.0% | 100.0% |
| brush | 84.4% | 96.4% | 100.0% | 100.0% |
| **总体** | **92.4%** | **95.4%** | **95.7%** | **96.4%** |

- **没有退化，总体略好。** v4 95.7%、v4.1 96.4%，官方模型 92.4%。锤子、橡皮、马克笔、刷子两者都是 100%；比官方模型提高的主要是刷子（84 → 100%）和橡皮（88 → 100%），和 v2 一样。
- **锅铲是唯一下降的类别**（93.6% → 83.0% / 79.7%），来自个别组在不同版本之间大起大落：flat_spatula flip_over 77.8%（官方）→ 45.3%（v2）→ 32.0%（v4）→ 100%（v4.1），flat_spatula serve_plate 100% → 100% → 100% → **18.8%（v4.1）**。每组只有 10 个回合，单组结果噪声大，但 18.8% 是稳定的失败，在用 v4.1 做锅铲任务之前值得查一下（比如某个目标姿态它到不了）。另外 short_screwdriver spin_vertical 上 v4 是 68.0%（其他模型 87–100%）。
- 和第 18 节一样的注意事项：每个模型都在自己的工作点上运行（手臂速度：官方 ×1、v2 ×1.95、v4 / v4.1 ×3.45），所以比较的是"各模型实际使用时"的表现，而不是同一个策略在不同条件下。
- 结合 29.6 节：速度训练让击打速度变得可控（v4.1 接触速度跟随指令的斜率为 0.95），同时没有损失普通位姿目标的工具使用能力。


## 31. v4.2：加大速度变化段的权重、增加速度变化、降低手臂探索噪声（设计；试跑作业 12）

**为什么。** 急减速是项目需要的能力，但到目前为止没有哪个版本改善过它：level 1 的减速段速度误差一直是 0.139–0.140 m/s，是匀速段的两倍（第 28 节）。原因有三个，各对应一项改动，再加上 v4.1 训练速度的问题：

1. **减速步只占跟踪奖励的约 3%**（每个确定性运行日志里加速 / 匀速 / 减速的占比都是 0.03 / 0.94 / 0.03），所以减速段做得好不好几乎不影响总回报。**改动 1，按阶段加权：** 参考轨迹在加速或减速的运动步（沿路径 |a_ref| > 1 m/s²），以及这类阶段结束后的 9 个控制步（0.15 秒），跟踪奖励乘以 5。这个"稳定窗口"覆盖速度变化之后的那段：加速后的超调（v4.1 击打时下落途中超速、接触前再减到 v\*，只保留了接近段峰值速度的 0.66–0.81，第 29.6 节），以及减速后的滞后。
2. **每条轨迹只在开头和结尾变速**，所以即使有急加速 / 急减速段，大部分时间仍在匀速巡航。**改动 2，轨迹中间加入速度变化：** 一部分轨迹（level 0 时 0.5 → level 1 时 0.75）在起步段和停止段之间加入 1..2 个（level 0）到 1..4 个（level 1）"事件"。一个事件是换到新的巡航速度，慢档（峰值速度的 [0.3, 0.55] 倍）和快档（[0.75, 1] 倍）交替出现；或者（占事件的 15% → 35%）"走走停停"：降到 0.03–0.08 m/s，保持 0–2 cm，再加速。每次变速都是五次 smoothstep，不超过该轨迹的加速度上限 a_max（3 → 6 m/s²）；以 abruptFrac（0 → 0.5）的概率正好用到 a_max 允许的最陡，否则最多长 2.5 倍。有事件的轨迹把起步段 / 停止段抽得短一些（0.6 倍，但不短于最短的急变段），给事件留出空间。
3. **手臂的探索噪声 σ ≈ 1.3**，比动作范围还宽，而且训练中从未变化（熵一直是 48.9）。要跟上快速的速度变化，手臂动作必须准确；噪声这么大时，变速附近采样到的动作大多是错的。**改动 3：** 开始训练时，把 7 个手臂动作的 log-std 在全部 6 行 SAPG 参数里降到 log 0.5（`--arm-sigma 0.5`）；手指的探索噪声、动作均值和价值网络都不变。如果更大的噪声有好处，PPO 可以再把它调高。
4. **训练速度：** v4.1 的训练速度只有 v4 的一半（A100 上 348 对 700 epoch/小时），因为每批重置要按难度分组各调用一次采样器（网格 0.1 时 11 组）。**改动 4：** 难度网格改为 0.25（5 组），L_max 一开始就是 1（v4.1 已经到了 1；每条轨迹仍在 [0, 1] 内抽取难度）。

**采样器改动的效果**（CPU 测试 `test_speed_change_profile`、`test_speed_changes_in_blocks`，v4.2 设置，1500 个起始位姿）：

| | level 0 | level 1 |
|---|---|---|
| 可行轨迹比例（不加速度变化时） | 0.90（0.90） | 0.88（0.88） |
| 有事件的轨迹比例、每条轨迹的事件数 | 0.49、0.65 | 0.74、1.75 |
| 含"走走停停"的轨迹比例 | 0.05 | 0.36 |
| \|a_ref\| > 1 m/s² 的时间占比（不加速度变化时） | 0.062（0.059） | 0.075（0.048） |
| 乘 5 倍权重的时间占比（变速段 + 之后 0.15 秒；不加速度变化时） | 0.15（0.13） | 0.20（0.12） |
| 轨迹平均时长 | 2.1 秒（2.1 秒） | 3.4 秒（3.0 秒） |

在这样的加速度下，一次变速只持续约 0.05–0.1 秒，所以变速时间占比的增长比变速次数的增长小；真正改变奖励分配的是稳定窗口和 5 倍权重：level 1 上，被加权的步数（运动时间的 20%）大约占跟踪奖励的一半（v4.1：约 6% 的时间，约 6% 的奖励）。每次变速都不超过 a_max（每个路点上 |d(v²)/ds| ≤ 2 a_max，已测试），路点的时间安排其他方面不变。

**设置**（`finetune_velocity/trajectory_v42.yaml`，由 `launch_from_pretrained.py --trajectory-config` 合并到 `trajectory.yaml` 之上）。`trajectory.yaml` 里所有新参数都是关闭的（`phaseWeight` 1、`speedChangeProb` 0），关闭时采样器抽取的随机数和以前完全一样，所以不加这个文件就能复现 v4.1 及之前的训练。

| 参数 | v4.2 | 含义 |
|---|---|---|
| `timed.phaseWeight` | 5.0 | 变速步和稳定窗口步在跟踪奖励里的权重 |
| `timed.phaseAccel` | 1.0 m/s² | \|a_ref\| 超过它就算变速步（和阶段统计一致） |
| `timed.settleSteps` | 9 | 变速阶段结束后仍加权的控制步数 |
| `speedChangeProb` | [0.5, 0.75] | 有事件的轨迹比例（level 0、level 1） |
| `speedChangeMax` | [2, 4] | 每条轨迹最多几个事件 |
| `nearStopFrac` | [0.15, 0.35] | 事件中"走走停停"的比例 |
| `speedChangeLow` | 0.3 | 慢档在峰值速度的 [0.3, 0.55] 倍 |
| `nearStopSpeed`、`nearStopDwell` | [0.03, 0.08] m/s、[0, 0.02] m | 走走停停时的速度和保持长度 |
| `curriculum.initLevel`、`levelGrid` | 1.0、0.25 | 改动 4 |
| `--arm-sigma`（启动脚本参数） | 0.5 | 改动 3；在起始模型旁边写出 `<checkpoint>_armsigma0.5.pth`，并在日志里打印每行 SAPG 参数修改前后的手臂 σ |

**代码。** `trajectory_goals.speed_change_profile`（生成事件，返回沿路径的速度系数）和 `phase_window`（变速步 / 稳定窗口的计数），都有 CPU 测试；`sample_motion_chunks` 把速度窗口乘以这个系数，并返回 `n_changes`；`SimToolRealTrajectory._traj_params_at` 传入新的参数范围；`SimToolRealTrajectoryTimed.compute_kuka_reward` 在末端速度窗口的中心时刻（也就是取 v_ref 的时刻）计算 a_ref，并给 `r_track` 加权；`launch_from_pretrained.py` 新增 `--trajectory-config` 和 `--arm-sigma`；`6_train_traj_a100.sbatch` 支持 `TRAJCFG`、`ARMSIGMA` 和 `EPOCHS`。

**新增统计**（训练和确定性运行日志里每行 `[trajectory] step` 的末尾；`summarize_play.py` 会读取）：`weighted share`（被加权的运动步占比）、`settle share` 及其 `|dv|`、`speed err after accel` / `after decel`（稳定窗口内有符号的 (沿 v_ref 方向的 |v| − |v_ref|) / |v_ref|：加速后 > 0 表示超调，减速后 > 0 表示还太快）、`blocks with speed changes`（比例，每条轨迹的事件数）。原有的加速 / 匀速 / 减速阶段统计不变（现在也包括轨迹中间的减速）。

**试跑**（`slurm/12_pilot_v42_mig.sbatch`，一个 MIG 作业，约 3.5–5 小时）：CPU 测试（失败就停止）→ 从 v4.1 epoch 2250 开始、带全部四项改动训练 2000 个 epoch（768 个环境，NODR，bounds 修复；前 20 个 epoch 只训练价值网络，所以最开始几行就是 v4.1 在 v4.2 轨迹上的表现）→ 在固定 level 1 上做确定性运行，每次 22 分钟（含启动时间）：试跑的最后一个模型和 v4.1，各自在 v4.1 的轨迹上（和第 28 节的比较一致）以及 v4.2 的轨迹上 → 汇总。

比较什么（v4.1 → v4.2 试跑，确定性运行，level 1，v4.1 的轨迹）：减速段 |dv| 0.139 m/s → 目标 ≤ 0.10；丢失率 0.37 → 不变差；静止成功率 0.93 → 不明显变差。在 v4.2 的轨迹上：两个模型的稳定窗口 |dv|，以及加速后 / 减速后的速度误差。2000 个 epoch 的 MIG 试跑规模小（第 25 节），所以减速误差明显下降就可以上 A100；没有变化还不能说明不行。如果跟踪变差，这四项改动可以分开检查：在覆盖文件里设 `phaseWeight` 1 或 `speedChangeProb` 0，或者 `ARMSIGMA=`（留空）使用模型原来的 σ。level 0（跟踪成功率 0.80）和施力评估（第 29.6 节）在 A100 训练后再测。

### 31.1 试跑结果（`60_v42_pilot`，作业 24415746）和逐项排除

3 小时 30 分钟正常结束：18 个测试全部通过；手臂 σ 按 SAPG 行从 1.98 / 1.62 / 1.28 / 0.95 / 0.87 / 0.88 改为 0.5（手指的 σ 平均是 9.3，远大于动作范围：训练时手指动作几乎是随机的；这次没有改）。日志里的 `SetCameraLocation` 报错无害（计算节点上没有相机）。

level 1 的确定性运行（每次 22 分钟，384 个环境）：

| | v4.1，v4.1 的轨迹 | v4.2 试跑，v4.1 的轨迹 | v4.1，v4.2 的轨迹 | v4.2 试跑，v4.2 的轨迹 |
|---|---|---|---|---|
| 减速段 \|dv\|（m/s） | 0.139 | **0.130** | 0.110 | 0.109 |
| 加速 / 匀速 \|dv\| | 0.072 / 0.072 | 0.075 / 0.072 | 0.069 / 0.066 | 0.071 / 0.068 |
| 丢失率 | 0.373 | 0.382 | **0.283** | **0.359** |
| 静止成功率 | 0.935 | 0.914 | 0.932 | 0.899 |
| 失败的轨迹 | 10.0% | 11.5% | 9.9% | 15.1% |
| d | 2.71 cm | 2.61 cm | 2.49 cm | 2.49 cm |
| 稳定窗口 \|dv\| | 0.119 | 0.122 | 0.095 | 0.100 |
| 减速后 / 加速后速度误差 | +0.33 / −0.08 | +0.26 / −0.14 | +0.07 / −0.09 | +0.09 / −0.13 |

1. **没有达到目标：** v4.1 轨迹上的减速误差只从 0.139 降到 0.130 m/s（目标 ≤ 0.10）。v4.1 完全复现了第 28 节的数字（0.139，丢失率 0.373），说明这个比较方法本身可靠。
2. **难点是轨迹末尾的停止。** 在 v4.2 的轨迹上，减速大多是轨迹中间在两个巡航速度之间切换，v4.1 本来就有 0.110。0.139 来自末尾急停到静止（最像击打的情况）；试跑在这里略好（0.130，停下后仍偏快的程度 +0.33 → +0.26）。
3. **加速后是跟不上，不是超调**（v4.1 −0.08，试跑 −0.14）：从击打评估（第 29.6 节）得出的"超调"猜测在这些轨迹上不成立。
4. **在试跑自己训练用的轨迹上稳健性变差了**（丢失率 0.28 → 0.36，失败 9.9% → 15.1%，静止成功率 0.93 → 0.90）。v4.1 的 smoke test 也出现过类似的过渡性下降，长时间训练后恢复了（第 28 节），但四项改动同时加，分不清原因。
5. 训练统计 2000 个 epoch 基本没动（跟踪成功率约 0.2，难轨迹减速 |dv| 0.11–0.15）。

**逐项排除**（每个一个 MIG 作业，同时运行；每个从 v4.2 去掉一项改动，其余和试跑相同；用 `SKIPBASE=1` 跳过 v4.1 的两次运行，用上表的数字）。去掉的改动只作用于训练（`EXTRA`）；确定性运行始终用完整的 v4.2 轨迹，所以四个模型在同样的轨迹上比较：

| 运行 | 去掉的改动 | 方法 |
|---|---|---|
| `61_v42_keepsigma` | 手臂 σ 0.5（保留模型原来的 σ） | `ARMSIGMA=none` |
| `62_v42_noweight` | 按阶段加权 | `EXTRA=task.env.trajectory.timed.phaseWeight=1.0` |
| `63_v42_nochanges` | 轨迹中间的速度变化 | `EXTRA=task.env.trajectory.speedChangeProb=0.0` |

和试跑对比的读法：去掉哪一项后 v4.2 轨迹上的丢失率回到 0.28 附近，就是那一项导致了稳健性下降；去掉哪一项后 v4.1 轨迹上的减速误差回到 0.139，就是那一项带来了改善。

### 31.2 逐项排除的结果（作业 24423785–87）和对照运行

三个作业都正常结束（2 小时 17–24 分钟），测试都通过，去掉的改动也都生效了（61 没有手臂 σ 那一行；62、63 有各自的 override 行）。level 1 的确定性运行，每次 22 分钟（v4.1 和完整试跑的数字来自第 31.1 节）：

| | v4.1 | v4.2 试跑（全部改动） | 61 保留 σ | 62 不加权 | 63 不加速度变化 |
|---|---|---|---|---|---|
| *v4.1 的轨迹：* 减速段 \|dv\|（m/s） | 0.139 | 0.130 | 0.129 | **0.135** | 0.127 |
| 丢失率 | 0.373 | 0.382 | 0.412 | 0.396 | 0.450 |
| 静止成功率 | 0.935 | 0.914 | 0.901 | 0.901 | 0.898 |
| 失败的轨迹 | 10.0% | 11.5% | 14.5% | 14.3% | 15.6% |
| 加速 / 匀速 \|dv\| | 0.072 / 0.072 | 0.075 / 0.072 | 0.080 / 0.074 | 0.080 / 0.075 | 0.084 / 0.075 |
| *v4.2 的轨迹：* 减速段 \|dv\| | 0.110 | 0.109 | 0.108 | 0.118 | 0.117 |
| 丢失率 | **0.283** | 0.359 | 0.379 | 0.341 | 0.368 |
| 静止成功率 | 0.932 | 0.899 | 0.884 | 0.911 | 0.907 |
| 失败的轨迹 | 9.9% | 15.1% | 17.6% | 13.2% | 16.2% |

1. **减速误差那一点改善来自按阶段加权**：去掉加权后，v4.1 轨迹上的误差回到 0.135（有加权的几次都是 0.127–0.130）。改善很小（约 −0.01 m/s，目标是 −0.04）。
2. **稳健性下降不是某一项改动造成的**：不管去掉哪一项，每次运行都变差了（v4.2 轨迹上丢失率 0.34–0.38，v4.1 是 0.28；静止成功率 0.88–0.91，v4.1 是 0.93）。去掉加权时下降最少（0.341、0.911），保留原来的手臂 σ 时下降最多（0.379、0.884），所以降低 σ 和速度变化都不是原因。四次运行的共同点是 MIG 上的微调本身（768 个环境、从 A100 模型出发重新初始化优化器、先训练 20 个 epoch 价值网络、共 2000 个 epoch）以及难度网格 0.25；v4.1 自己的 MIG smoke test 也出现过稳健性下降，在 A100 上恢复了（第 28 节）。
3. 丢失率相差 0.02 左右在运行噪声范围内（每次运行 600–770 条轨迹），所以几个排除实验之间的排序不可靠；但它们和 v4.1 的差距（0.06–0.10）是真实的。

**对照运行** `64_v41_control`：同样的作业，但关掉所有 v4.2 改动（v4.1 原来的 σ、阶段权重 1、无速度变化、难度网格 0.1），也就是把 v4.1 本身在 MIG 上再微调 2000 个 epoch。如果它也像上面四次一样丢失稳健性，说明下降来自 MIG 微调本身，这些试跑只能互相比较（要靠 A100 训练来判断）；如果它保持 v4.1 的数字，说明是 v4.2 的改动合起来损害了稳健性。

## 32. 执行器极限测试：任何手臂指令最多能停得多好？（作业 13）

**为什么。** 到目前为止，所有训练方面的改动对 level 1 减速误差的影响最多只有百分之几 m/s（v4 → v4.2：0.14 → 0.13 m/s）。要么是策略没学会手臂能做到的事，要么是手臂本身做不到更好：关节目标最快只能以约 0.52 rad/s 移动（armMovingAverage 0.1 × dofSpeedScale 1.5 × armSpeedMult 3.45；运动时 20–35% 的手臂动作顶在这个上限），而且关节是通过 PD 驱动跟随目标的，有滞后。这个测试用一个"不会看错参考轨迹"的控制器替换策略的手臂动作，把这两种可能分开。

**脚本手臂**（`isaacgymenvs/tasks/simtoolreal/oracle_control.py`，任务 `SimToolRealTrajectoryTimedOracle` 在 `oracle_env.py` 里，只用于确定性运行）。轨迹运动期间，手臂的 7 个动作来自一个知道参考轨迹的控制器：期望的末端速度 = 参考速度（可以提前几步取）+ 增益 × 位置误差，期望角速度 = 参考角速度 + 增益 × 姿态误差；用手臂的雅可比矩阵（Isaac Gym 提供的第 7 连杆雅可比，平移到工具头部点；阻尼最小二乘）换算成关节速度；然后经过和策略完全相同的动作通道（动作限制在 [-1, 1]）。关节速度转换成动作有两种方式：

- *rate*：目标按指令的关节速度移动（就是策略动作的含义）；
- *lead T*：把目标放在关节前方 T 秒（沿指令速度方向），由驱动把关节拉过去；要停下时，在速度上限允许的范围内尽快把目标拉回到关节当前位置。

手指始终用策略的动作（要握住工具），非运动阶段手臂也仍由策略控制。环境分成 17 组：第 0 组是 v4.1 本身（同条件的对照），第 1–16 组是控制器，参数为模式 rate / lead 0.05 / 0.10 / 0.20 秒 × 前馈提前 0 / 5 步 × 增益 5 / 15 1/s。每组统计和任务本身的统计定义相同（按参考加速度划分阶段，|dv| 用 3 步平均的头部速度），另外统计减速时手臂动作顶在 ±1 的比例。

**怎么读。** v4.1 在 level 1、v4.1 的轨迹上减速段 |dv| 是 0.139 m/s（加速 / 匀速 0.072）。如果最好的脚本设置能停得明显更好（比如 ≤ 0.07），说明限制在策略，训练方面的改动仍有空间；如果它也停在 0.12–0.14 附近，并且减速时动作都顶在 ±1，说明手臂的速度上限和驱动决定了下限，要改的是控制参数（armSpeedMult、速度上限、驱动增益）或参考轨迹的 a_max，而不是训练。脚本控制器只代表这一类控制器能做到的程度，所以只有在"结果差"并且"动作饱和"同时出现时，才是物理下限的有力证据。

```bash
sbatch finetune_velocity/slurm/13_oracle_mig.sbatch      # 测试、55 分钟运行、最后一张 [oracle] 表
```
CPU 测试：`python finetune_velocity/tests/test_oracle.py`（头部点的雅可比、阻尼最小二乘、姿态误差、两种动作模式、分组）。

### 32.1 作业 13 的结果，以及对 level 1 限制因素的离线复查

**作业 13（24427164）没有回答关于手臂能力的问题。** 第 0 组（v4.1 本身）复现了原来的数字（每条轨迹丢失率 0.38，|dv| 0.074 / 0.071 / 0.135），但所有脚本控制器设置都远差于策略，连匀速段都跟不好（每条轨迹丢失率 0.75–0.83，匀速 |dv| 0.14–0.44，减速 0.23–0.48），而且增益越大、提前量越大越差：没有驱动模型的反馈控制器会振荡。它还把每个关节的动作单独截断，一旦某个关节到上限，运动方向就被改变。一个连匀速都跟不上的控制器，无法说明手臂急停的能力。原因以及真正限制 level 1 的因素，随后用离线方法做了检查（不用模拟器，脚本在 `finetune_velocity/tools/`）：

1. **手臂的动力学**（`arm_inertia.py`：URDF、环境默认手臂姿态、0.33 kg 锤子；驱动增益来自 `utils.populate_dof_properties`）。肩部关节的有效惯量 3.7–4.6 kg·m²，kp 600、kd 27：固有频率 1.8–2.0 Hz，阻尼比 0.26–0.28（这些增益是按"包含电机转子惯量"时 ζ = 0.3 设计的，而模拟中没有加转子惯量）。手臂是一个欠阻尼的约 2 Hz 系统：目标直接停下，手臂会来回振荡，脚本控制器出现的正是这种情况。
2. **执行器不是限制**（`actuation_floor.py`）。假设由一个关节驱动工具头，在真实限制下（目标速度上限 0.52 rad/s、动作 [-1, 1]、PD 驱动、60 Hz），已知整条参考轨迹时（策略能看到 0.5 秒后）的最优动作序列，对 v4.1 的 level 1 轨迹能做到 |dv| 0.009 / 0.000 / 0.006 m/s（肩部关节；肘部 0.018 / 0.013 / 0.012），而 v4.1 是 0.072 / 0.072 / 0.139。减速时有三分之一的动作顶在上限：急停需要提前、用力地把目标往回拉，并按手臂的振荡特性来安排，但这是做得到的。这个模型忽略了关节之间的耦合、重力变化和转动，所以真实下限会更高，但不会高出 10–20 倍。因此作业 13 之后提出的刹车测试没有必要做。
3. **level 1 的速度奖励对误差的改进回报很小**（`timing_bias.py`）。速度奖励是 exp(-|dv| / (σv max(|v_ref|, 0.1)))，σv 在 level 1 退火到 0.15（Leo 的成功阈值，却被当成奖励核的宽度），所以减速时的容差只有约 0.03 m/s。把减速误差从 0.14 降到 0.10 m/s，每步奖励只从最大值的 0.011 升到 0.033（+0.021）；如果用 level 0 的 σv 0.5，同样的改进值 +0.103；匀速段 0.072 → 0.05 m/s：+0.061 对 +0.121。位置奖励受影响较小：d 2.7 cm 时 σpos 0.01 m 仍有斜率（每米 6.7，σpos 0.05 时是 11.6）。注意：v4.2 的阶段加权（5 倍）已经把减速步的回报提高了 5 倍，比宽核的效果还大，但在 2000 个 epoch 的 MIG 试跑里只改善了 0.01 m/s；而那次试跑的数据量只相当于约 60 个 A100 epoch（768 个环境对 24576 个），太少，无法判断这两种方法在正式规模下是否有效（第 25 节：1 小时的试跑从未显示出学习效果）。
4. **速度比较里有半个控制步的时间错位。** 头部速度是 (p_t − p_{t−3}) / 3dt，中心在 1.5 步之前，但比较用的是 `tau_v = clock − 0.5 (velWindow − 1)`，也就是 1 步之前的 v_ref。一个完美跟随者会被多算 a·dt/2 的误差：level 1 加速或减速时平均 0.015 m/s（6 m/s² 时最多 0.05），这让它在这些步损失 40% 的速度奖励，而且奖励会鼓励比参考提前半步。和 0.14 相比很小，但这是错的；修正是 `tau_v = clock − 0.5 velWindow`。

**这意味着什么。** level 1 急停差不是手臂做不到，而是学习的问题。有两个原因都和数据相符：学习信号弱（减速步只占运动步的 3%，而且在窄核下改进的回报很小），以及 level 1 轨迹训练得太少（v4.1 在训练后期才达到 L_max 1）。提高信号（宽核、阶段加权）针对第一个原因；在 L_max 1 上训练更久针对第二个。只有 A100 训练才能区分它们，并且需要一个训练同样久、但不改奖励的对照运行（第 33 节）。

## 33. v4.3：加强 level 1 的学习信号，并与对照运行比较（smoke 作业 14，然后两次 A100 训练）

**设计**（`trajectory_v43.yaml`，从 v4.1 epoch 2250 开始，其余和 v4.1 相同）：
1. **宽核 + 窄核的跟踪奖励**（`timed.wideShare` 0.5、`sigmaPosWide` 0.05 m、`sigmaVWide` 0.5）：位置项和速度项都用 q = 0.5 exp(-err / σ_level) + 0.5 exp(-err / σ_wide)。窄核那一半和以前一样奖励精度（level 1 时 σ 收紧到成功阈值）；宽核那一半（level 0 的宽度，策略在那里学得好）在窄核回报很小的地方继续奖励改进：减速误差 0.14 → 0.10 m/s 每步值 +0.062，原来是 +0.021（3 倍），匀速 1.5 倍（32.1）。代码在 `trajectory_goals.tracking_kernel`。
2. **阶段加权 5 倍**，和 v4.2 相同（加速 / 减速步及其后 0.15 秒；这是 MIG 试跑里唯一有改善的改动）。两者合起来，减速步上同样改进的回报约是 v4.1 的 15 倍。
3. **速度窗口时间错位的修正**（32.1，`trajectory_goals.velocity_window_centre`）：头部速度和窗口真正中心（k_eff / 2 步之前）的 v_ref 比较。这现在是 `trajectory.yaml` 的默认（`timed.legacyVelCentre: false`），所以对照运行和之后所有评估（包括 v4.1）都用它；`legacyVelCentre: true` 可以复现旧的比较方式。
4. 不沿用 v4.2 的其他改动：轨迹中间的速度变化、手臂 σ、难度网格（31.2 中没有效果或有代价）。L_max 从 1 开始（`curriculum.initLevel`），也就是 v4.1 结束时的水平。

**对照运行**（`trajectory_v43_control.yaml`）：从同一个模型继续训练 v4.1 同样长的时间，起始难度和时间修正相同，其他都不改。v4.3 和对照比较，就能把奖励改动的效果和"在 L_max 1 上多训练"的效果（32.1 里的另一种解释）分开。

**Smoke 测试**（`slurm/14_smoke_v43_mig.sbatch`，MIG，约 40 分钟）：CPU 测试（20 个，新增 `test_velocity_window_centre`、`test_tracking_kernel`），然后用 `trajectory_v43.yaml` 从 v4.1 训练 200 个 epoch，然后检查：任务打印的设置（wide kernel share 0.5、phase weight 5、velocity window centre exact）、报错、第一行和最后一行 `[trajectory]`（行末是窄核的平均值 `narrow q_pos ... q_v ...`；行中前面的 `q_pos` / `q_v` 是混合后的值）、跟踪奖励是否出现 NaN、epoch 100 和 200 的模型是否保存。它只检查代码能不能跑，不判断学习效果。

**A100 训练**（smoke 测试通过后；两个同时提交，各 8 小时）：
```bash
CK=runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth
sbatch --export=ALL,NAME=66_v43_a100,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v43.yaml,EXTRA=train.params.config.bounds_loss_coef=0.01 finetune_velocity/slurm/6_train_traj_a100.sbatch
sbatch --export=ALL,NAME=67_v43_control,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v43_control.yaml,EXTRA=train.params.config.bounds_loss_coef=0.01 finetune_velocity/slurm/6_train_traj_a100.sbatch
```
**怎么判断**（在 level 1、v4.1 的轨迹上做确定性运行，三个策略都用时间修正，在相同 epoch 比较）：v4.3 的减速 |dv| 比对照至少低 0.02 m/s，且丢失率比对照高不超过 0.03 → 学习信号是限制因素；两者改善程度相同 → 是 L_max 1 上训练时间的问题；两者都没改善 → 限制在别处，训练方面的改动到此为止。然后对较好的那个做 DexToolBench 和击打评估。

### 33.1 v4.3 的最终评估，以及 scratch 文件数配额

v4.3（`66_v43_a100`，epoch 2250）是本项目的最终模型。两次 A100 训练都跑满了 8 小时（两边都按间隔保存了 epoch 250 / 1000 / 2250 的模型；rl_games 只在奖励没有创新高时才保存这种间隔模型）。训练统计（采样动作、所有难度混合；v4.3 对对照组，训练最后六分之一）：丢失率 0.207 对 0.244，难轨迹丢失率 0.333 对 0.394，d 2.31 对 2.42 cm，减速 |dv| 0.127 对 0.134，难轨迹减速 0.147 对 0.154，加速 / 匀速相同（0.095 / 0.094 对 0.096 / 0.096）。确定性运行：按作业 `15` 的方法，结果出来后补上。

**Scratch 配额（12 月 6 日）。** 课程组 `zt-cmsc848x` 超出了 BeeGFS 的文件数（chunk）上限：已用 675,285，上限 450,000（`beegfs-ctl --getquota --gid <gid> --mount=/scratch/zt1`），而容量没超（85 / 93 GiB）；`scratch_quota` 只显示容量。组的 scratch 里不能新建任何文件（git pull 也失败），而本项目自己的文件夹只有约 4 万个文件，所以要由组（课程老师 / HPC 管理员）解决。在此期间，作业从 home 里的一个克隆运行，用 `SIMTOOLREAL_DIR` 指定（`slurm/_common.sh`），scratch 里的 `.venv`、`pretrained_policy` 和需要的 `runs/<name>` 用链接接入，输出写在克隆里。

**最终模型还要做的评估**，都用现有的评估工具：level 0 和 level 1 的确定性运行，与对照组和 v4.1 比较（运行中）；击打评估（29.3–29.6），与官方模型、v4、v4.1 比较；DexToolBench（30）。没有做的：Leo 的 sweep / slice / slice_tomato / flick（29：第一阶段是 plate（即测力计）和 nail；sweep 推迟，其余不在计划内）。

## 34. 击打视频：根据记录的仿真状态离线渲染

计算节点没有图形输出（相机是关闭的），所以视频分两步做：
1. **记录**（`slurm/16_record_strike_mig.sbatch`，MIG，约 25 分钟）：`run_strike_eval.py --record <file>.npz` 在每个控制步（60 Hz）记录前几个环境里每个刚体（机械臂各连杆、手、锤子、目标锤子、桌子、测力板）的位姿，以及各物体的刚体名称和每个环境的击打指标。运行：官方模型（位姿目标，最后一个目标在表面以下 2 cm，v\* 0.4 m/s）和最终模型 v4.1（v\* 0.2 和 0.4 m/s；作业 24434631，`RUN=52_v41_a100,EPOCH=2250,LABEL=v41`），木槌打测力板；每段记录的 8 个环境都击中了。
2. **渲染**（`force_eval/render_strike_video.py`；numpy、matplotlib、ffmpeg；不需要 Isaac Gym）：把每个刚体在 URDF 里的可视网格放到记录的位姿上（被 `collapse_fixed_joints` 合并的连杆挂到它被合并进的刚体上；默认用完整精度的网格，`--detail 1` 用顶点聚类简化，供快速预览），用平面着色画出来；每段记录左右并排，各自在第一次接触处对齐：先按真实速度播放接触前 1.5 秒到接触后 0.6 秒，再以 1/4 速度慢放接触前后 0.4 秒。这里没有任何仿真、插值或平滑：每一帧就是一个记录下来的控制步。展示哪个环境由固定规则决定：在记录的环境中击打成功的那些里，取接触速度误差的中位数，画面上会注明；半透明的锤子是策略当前的目标位姿，虚线是参考的锤头路径。**定时轨迹的目标锤子：** `goal_object` 这个物体只在目标被（重新）设定时才写进仿真器，所以在一条定时轨迹里它一直停在轨迹的起始位姿，而策略每个控制步拿到的是不断移动的参考（`goal_states` / `_ref`）。第一版视频画的是这个没有更新的物体，所以目标看起来比锤子落后好几厘米。现在渲染器对定时轨迹画的是：MOVE 阶段开始时该物体的位姿，沿记录下的参考锤头路径（`ref_head`）平移（挥击过程中朝向不变）。这样画出来，v4.1 的锤子跟目标的偏差在约 1 cm 以内，没有时间滞后（两个速度下最佳时间平移都是 0–1 个控制步）。官方模型的这个物体就是它实际看到的路点目标，按记录原样画；它大约在路点设定后 12 个控制步（0.2 秒）到达该路点。CPU 测试：`tests/test_render_strike.py`（用机械臂正向运动学生成的合成记录）。

**完整过程**（`--episode --speed 0.5 --half 0.30 --lift 0.12 --size 7`）：记录从环境重置开始，所以也包含抓取。加 `--episode` 后，视频从锤子落定在桌上（生成时的下落之后）一直播到接触后 0.6 秒，按给定的播放速度，然后是同样的接触慢放；视角更宽，并标出当前阶段（抓取 / 拿起并移到起点 / 击打 / 接触；依据记录的锤子高度、MOVE 阶段开始的时刻和接触时刻）。v4.1，v\* 0.4 m/s，环境 7：0.57 秒拿起，2.32 秒开始击打，2.57 秒接触（`v41_full_episode.mp4`）。`--wide` 改为拍整个场景（机械臂从底座起、桌子、锤子、测力板；`--half 0.55 --lift 0.15 --zoom 1.45 --elev 12`，`v41_full_episode_wide.mp4`）。不画地面：桌子在仿真里是一个 0.475 × 0.4 × 0.3 m 的盒子，悬在机械臂底座平面以上 0.23–0.53 m。记录下来的机械臂运动是平滑的（到接触为止，4 号和 7 号连杆的速度方向没有来回反转；偏离 15 步滑动平均的幅度均方根 3–6 mm）；v4.1 腕部的平均速度约为官方模型的两倍（0.22 对 0.10 m/s）。

`--slow 0` 去掉慢放部分（用于只要正常速度的视频，例如 `--episode --speed 1 --slow 0`）。

幻灯片 / 报告的说明文字："Rendered offline from recorded Isaac Gym simulation states (60 Hz)."

### 33.2 最终评估：最终模型仍是 v4.1

确定性运行（三个模型都用修正后的速度窗口中心；两个新训练都用 epoch 2250）：

| | v4.3 | 对照组（v4.1 在全难度下继续训练） | v4.1 |
|---|---|---|---|
| level 0：跟踪 / 丢失 / 静止，减速 \|dv\| | 0.807 / 0.022 / 0.972，0.053 | 0.804 / 0.013 / 0.968，0.052 | 0.806 / 0.018 / 0.968，0.052 |
| level 1：跟踪 / 丢失 / 静止 | 0.109 / 0.398 / 0.906 | 0.110 / 0.396 / 0.942 | 0.123 / 0.386 / 0.933 |
| level 1：失败的轨迹，减速 \|dv\| | 15.3%，0.135 | 8.8%，**0.117** | 10.4%，0.147 |

击打评估（每个策略，木槌打测力板：v_c 对 v\* 的斜率、速度误差中位数、按指令速度击打成功的比例）：v4.1 0.95 / 0.10 / 0.69；`v41_check`（用当前代码重测 v4.1，作业 24432659–60）0.95 / 0.10 / 0.69，完全相同，说明不是代码的问题；**v4.3 −0.09 / 0.60 / 0.00；对照组 −0.03 / 0.83 / 0.00**：两者不管 v\* 是多少，都以约 0.12–0.14 m/s 击打，和官方模型一样。

1. v4.3 的奖励改动在 level 1 上没有胜过对照组（第 33 节的标准没有满足）。
2. 在全难度下继续训练 v4.1 8 小时，level 1 的跟踪变好了（减速 |dv| 0.147 → 0.117，失败的轨迹 10.4% → 8.8%），但**两个继续训练的模型都失去了按速度击打的能力**。两者的共同点：从 v4.1 epoch 2250 再训练 8 小时、一开始就 L_max 1、奖励里有速度窗口时间修正。具体是哪一个原因没有测试；击打不在训练用的轨迹里（先到一个设定位姿，再直线打向表面），所以在轨迹上继续训练，可能让策略偏离击打这种动作。
3. **最终模型仍是 v4.1（52_v41_a100 epoch 2250）**：它是唯一能按速度击打、且所有评估都齐全的模型（第 28–30 节）。v4.3 的 DexToolBench 超时未完成，没有重跑。
