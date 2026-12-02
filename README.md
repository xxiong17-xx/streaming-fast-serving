# 流式视频 Draft/Refine 可行性验证 · 代码包

对应文档《流式视频 Draft/Refine 方案：可行性验证计划》第 1–3 步。第 4 步（真正的两卡流水线）等前三步通过后再写。

所有模型代码直接用 krea-ai/realtime-video 仓库（它是 Self-Forcing 的 fork，推理路径与 Self-Forcing 逐行一致），所以 1.3B（Self-Forcing DMD）和 14B（Krea Realtime）跑在同一套代码上，draft latent 可以直接加噪交给 14B。不需要 Docker，不需要下载 Wan2.1-14B 原始权重。

```
dr/            核心：KV cache 控制（engine.py）、离线顺序模拟（sim.py）、变体命名（variants.py）
scripts/       s0 选 prompt → s1 编码+自检 → s2 网格+评测+汇总 → s3 计时
setup/         安装与下载脚本
tests/         CPU 小模型逻辑测试（无需 GPU 和权重）
```

## 0. 安装（约 1 小时，磁盘约 45 GB 权重 + 26 GB VisionReward）

```bash
cd dr_val
bash setup/install_gen.sh          # conda env drgen：python 3.11 + torch 2.8；克隆三个仓库到 third_party/
conda activate drgen
bash setup/download_weights.sh     # T5+VAE+tokenizer、Self-Forcing 1.3B、Krea 14B
bash setup/install_eval.sh         # 两个评测 env：dreval（VBench/RAFT/MUSIQ）、vr（VisionReward）
```
驱动不支持 CUDA 12.8 时：`TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash setup/install_gen.sh`。
可选：先跑 `python tests/test_cpu_tiny.py` 确认安装后的代码逻辑无误（CPU 即可，约几分钟）。

## 1. 环境与基线（第 1 步）

**先试跑 3 条 prompt**（慢动作 / 快动作 / 镜头运动各 1 条，第 1 条兼作长流 prompt）。试跑看到明显信号再决定是否扩大，扩大时已跑完的结果全部复用。

```bash
conda activate drgen
python scripts/s0_select_prompts.py        # runs/prompts.json，3 条；不合适的可以手动换
python scripts/s1_encode_prompts.py        # 预算 T5 嵌入到 runs/embeds/，之后生成不再加载 T5
python scripts/s1_checks.py                # 全部自检，只用 1 条 prompt（约 20–25 分钟）
```

| 检查 | 做什么 | 看什么 |
|---|---|---|
| exact | 1.3B 出 draft，再用 1.3B 在 t*=1000 "精修"（复用同一份噪声） | 必须与 1.3B 基线逐元素一致，证明加噪/时间步/KV cache 代码正确 |
| refine13 | 1.3B 同时当 draft 和精修，t* = 625/833/937 | 视频无伪影；‖R−D‖/‖D‖ 随 t* 增大 |
| mem | 14B 单卡跑 7 段（有/无锚点），再把 1.3B+14B+VAE 放同一张卡跑最坏情况 | 峰值显存；`one_gpu_layout_ok` 决定第 2 步用哪种布局 |
| base | 1.3B、14B（Krea 原生）及三个 14B 对照：raw 首帧 / 无 t=0 步 / 锚点 | 抽看视频，判断 Krea 的两个细节是否影响画质（见下文“与文档的差异”） |
| dr | 一组 draft/refine（B, t*=625）冒烟测试 | 能跑通、画面正常 |

通过条件（文档）：14B 稳定跑完 7 段；单段精修无明显伪影。
**发回给我：** `runs/step1/summary.json`，以及你抽看视频的印象（`runs/step1/*/<变体>/*.mp4`）。

## 2. 质量验证（第 2 步，离线）

生成结果只取决于“谁以谁为上下文”，所以顺序执行与真实流水线输出完全一致。

```bash
# 主网格：A/B/C × t*(625/833/937) + 2 个基线 = 11 组 × 3 条 prompt = 33 个视频；
# 两卡各放一套模型，按（prompt, 变体）对分摊（约 20 分钟）
CUDA_VISIBLE_DEVICES=0 python scripts/s2_grid.py --set main --shard 0 --num_shards 2 > runs/grid0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/s2_grid.py --set main --shard 1 --num_shards 2 > runs/grid1.log 2>&1 &
# 若第 1 步显示单卡放不下：python scripts/s2_grid.py --set main --layout split   （1.3B 在卡0、14B 在卡1，单进程）

# 评测（可中断续跑）
conda activate dreval
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_flow.py --root runs/step2       # Warp Error、边界比、光流幅度
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_vbench.py --root runs/step2     # VBench 6 个质量维度（含 dynamic degree）
conda activate vr
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 0 --num_shards 2 &
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 1 --num_shards 2 &

conda activate drgen
python scripts/s2_summarize.py --root runs/step2       # → runs/step2/summary.md
```

`summary.md` 自动给出：每组的质量保持率（VisionReward）、边界比相对 14B、dynamic degree、通过判定，以及按文档“结果怎么读”对 A/B/C 的解读。阈值可调：`--ret 0.8 --bnd 1.1 --dd_tol 0.1`。只有 3 条 prompt 时，表头会标注“试跑”：只看大差距和逐 prompt 的配对结果，处在边界上的组是加 prompt 的理由，不算结论。
**发回给我：** `runs/step2/summary.md`。我据此选出 2–3 组最好的，再跑（同样只用这 3 条 prompt）：

```bash
# 锚点 / 写 cache（保留 vs 跳过）/ 首帧处理 的对比，只在最好的几组上做
python scripts/s2_grid.py --set ablate --best dr_B_t625 dr_C_t833
# 长流漂移：1 条 prompt × 30 秒（40 段）
python scripts/s2_grid.py --set main --layout split > runs/grid.log 2>&1
python scripts/s2_eval_flow.py --root runs/step2_long --musiq     # 每 2 秒 MUSIQ 的标准差（dreval env）
```

**需要扩大样本时**（例如某组处在通过线附近）：
```bash
python scripts/s0_select_prompts.py --n 15 --n_long 4   # 前 3 条与试跑相同
python scripts/s1_encode_prompts.py                     # 只编码新增的
# 再运行上面同样的 s2_grid / 评测 / 汇总命令：已完成的（prompt, 变体）自动跳过，VBench 自动重评有新视频的组
```

变体命名（`dr/variants.py`）：`dr_<A|B|C|A2|C2>_t<625|833|937>[_anc][_skip][_raw][_nopol]`。
`_anc` 首段锚点；`_skip` 精修端跳过写 cache 前向；`_raw` 14B 上下文首帧不重编码；`_nopol` 去掉 14B 的 t=0 步。
A2 / C2 是可选对照：上下文长度与 B 相同（2 段），用来区分“上下文旧”与“上下文短”两种效应。

## 3. 理论加速比（第 3 步）

```bash
python scripts/s3_timing.py --dev13 cuda:0 --dev14 cuda:1 --variants <第2步通过的组>
```
测 c_s、c_l（按上下文长度分别测）、t_sync、写 cache、跳过（含 RoPE 平移，并非免费）、合并前向、VAE 解码、单帧编码、跨卡拷贝，并按代价模型算每组加速比、实时比和首段延迟。
**发回给我：** `runs/step3/timing.md`。

## 与文档的差异 / 实现中发现的问题（请先看）

1. **Krea 默认每段是 6 次 14B 前向，不是 5 次。** Krea 的服务端和网页 demo 默认 `num_denoising_steps=5`，时间步 [1000, 937, 833, 625, 0] 中最后的 0 也会做一次前向（对近乎干净的输入再“抛光”一次），另外每段还有一次 KV 重算。文档的代价模型按“4 步 + 1 次写 cache”算。两边都计入这一步（`polish=True`，默认）时，理论上限变成：m=1、保留写 cache 为 1.0×，m=1、跳过为 1.5×，m=2、跳过为 1.0×。第 1 步的 `base14_nopolish` 用来看这一步对画质是否必要；若不必要，可以两边都去掉（`_nopol`），回到文档的上限表。
2. **有 t=0 这一步时，“跳过写 cache”几乎不损失信息。** 跳过模式复用最后一次前向的 K/V；有 t=0 步时那就是一次干净输入的前向，和重算很接近。这对 f=0 的方案是利好，但要以消融结果为准。
3. **Krea 的滑窗首帧要过一遍 VAE。** 从第 2 段起，Krea 把上下文第 1 帧换成“解码出的像素帧再编码成图像 latent”（让上下文看起来像视频开头）。在两卡流水线里，这意味着精修端需要 R 流的像素：要么 GPU1 自己解码+编码（计时里已计入 t_vae+t_enc），要么等 GPU0。`_raw`（直接用 latent）和 `_anc`（锚点提供真正的首帧）两种变体可以绕开，第 1 步 `base14_raw` 先看 14B 本身对此敏不敏感。
4. **跳过写 cache 需要平移 RoPE。** Krea 每段都把上下文放回窗口起点重新编号位置，所以复用的 K 必须从旧位置旋转到新位置（已实现，CPU 测试验证与直接计算一致）。这一步在 14B 上要搬 3–4 GB 的 K/V，耗时第 3 步实测。
5. **A6000 上合并前向大概率省不了时间。** 3 帧 = 4680 token，14B 前向已是算力瓶颈，6 帧一次前向和两次 3 帧前向 FLOPs 相同。第 3 步会测 `fuse` 验证。
6. **A/B/C 上下文长度不同**（A、C 1 段，B 2 段）。按文档原样实现；另加 A2/C2 作长度对齐的对照（可选）。
7. **单卡同时放 1.3B+14B 很紧。** 14B 权重 26.6 GiB + 锚点时 KV 10.7 GiB + 1.3B 2.6 GiB + 其 KV 3.2 GiB + VAE 解码峰值，约 45–46 GiB。第 1 步 `mem` 实测；放不下就用 `--layout split`。
8. Krea 仓库在只有 FlashAttention-2 的机器上（如 A6000）注意力会报 NameError（`flash_attn_func` 只在 FA3 分支里导入）。这里默认用 PyTorch SDPA（精确，无需额外安装），`DR_ATTN=fa2` 或 `sage` 可切换。
9. VisionReward 官方脚本把回答与小写 `yes` 比较；这里改为大小写不敏感，并保存原始回答。

## 预计耗时（2× A6000，试跑 3 条 prompt）

按 SDVG 报告的“A6000 上 14B 每段约 11 秒”推算；第 1 步 `mem` 会打印实测的每段耗时，偏差大时我再重估。

| 步骤 | 时间 |
|---|---|
| 安装 + 下载权重（磁盘约 100 GB） | 1–2 小时，主要看网速 |
| 第 1 步自检（1 条 prompt） | 约 20–25 分钟 |
| 第 2 步主网格（3 prompt × 11 组） | 约 20 分钟 |
| 评测：光流 + VBench 两卡并行，再 VisionReward 两卡 | 约 30–40 分钟 |
| 消融（3 prompt × 约 10 组）+ 长流（1 条 × 30 秒）及评测 | 约 1.5 小时 |
| 第 3 步计时 | 约 15 分钟 |

试跑合计约 3–4 小时机器时间（不含安装）。扩大到 15 条 prompt 时，主网格和评测再加约 3 小时。
