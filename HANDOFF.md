# GeLoc3r 重构项目 —— 交接文档

> 给接手的 Claude Code session:请先完整读完本文件。本目录(v3)是唯一的工作副本,
> 所有改动都在这里做。下面给出项目目标、已查明的问题、已完成的修改、当前卡点和待办。

---

## 0. 一句话概括

这个代码库是 Reloc3r(双视图相对位姿回归)的一个 "FAR" 变体,目标是让它**忠实实现
GeLoc3r**(arXiv 2509.23038,训练期几何一致性正则)。经诊断,GeLoc3r 的三个组成部分
当前**没有一个在工作** —— 实际跑的等于普通 Reloc3r 位姿回归。已修好其中 1 个,
另外 2 个待修。

---

## 1. 项目目标

让训练管线忠实实现 GeLoc3r:在**训练期**用几何方法产生一个位姿 `P_solver`,
对回归位姿头做"另一层监督";**推理期只用回归头**(不跑几何,保持速度)。

---

## 2. 关键路径与环境

| 用途 | 路径 |
|---|---|
| **工作副本(在这里改)** | `/scratch/jingxing/reloc3r_FAR_onlyworkonscannet_v3/reloc3r_FAR_onlyworkonscannet` |
| v2 原版(勿动,作参考) | `/scratch/jingxing/reloc3r_FAR_onlyworkonscannet_v2/reloc3r_FAR_onlyworkonscannet` |
| 当前线上训练的 checkpoints(**勿动/勿 resume 进去**) | `/scratch/yihangzu/checkpoints` |
| MASt3R 预训练权重 | `/scratch/jingxing/reloc3r_FAR_onlyworkonscannet/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth` |
| Python 环境 | `/home/jingxing/miniconda3/envs/reloc3r/bin/python` |

- 当前登录机**没有 GPU**(`nvidia-smi` 失败);训练要在 GPU 节点上跑。
- 关键源文件:模型 `reloc3r/reloc3r_relpose.py`(`Reloc3rRelpose`、`FusionTransformer`);
  损失 `reloc3r/loss.py`(主入口 `loss_of_one_batch`、`compute_far_loss`、`enhanced_ransac`);
  训练脚本 `train.py`;启动脚本 `scripts/train.sh`。

---

## 3. 参考论文 GeLoc3r(arXiv 2509.23038)的方法

"Enhancing Relative Camera Pose Regression with Geometric Consistency Regularization"

- **训练期**:GT 深度 → 稠密 3D-2D 对应 → FusionTransformer 学习对应点权重 →
  加权 RANSAC 解出几何位姿 `P_solver`。
- **推理期**:只用回归头,不跑几何。
- 三个损失(权重 λ_pose=0.8, λ_consistency=0.1, λ_desc=0.1):
  - `ℒ_pose` —— 普通回归位姿损失。
  - `ℒ_consistency`(Eq.7)= `AngularError(P_regression, P_solver)`。
  - `ℒ_descriptor`(Eq.8)= `-∑_i w_i · sim(d_i^src, d_i^proj)`,
    其中 `d_i^proj = Descriptor(Π(P_reg · p_i^3D))`(用回归位姿把 3D 点投到第二张图、采样描述子)。
- 冻结:encoder、descriptor heads(**预训练 MASt3R**)、RANSAC。可训练:decoder、pose head、FusionTransformer。
- ⚠️ **待确认**:RANSAC 不可导,FusionTransformer 的 `w_i` 究竟靠什么梯度训练,论文摘要/HTML
  没讲清。需抠出论文的 **Algorithm 1**(见待办任务 7)。合理推测:`w_i` 由 `ℒ_descriptor`
  (Eq.8 里就含 `w_i`)提供梯度。

---

## 4. 诊断结论:原代码的 3 个 bug

GeLoc3r 的三个 loss 一一对照代码,**坏了三个里的全部**(`ℒ_pose` 正常):

### Bug 1 —— 描述子头是"随机 + 冻结"(✅ 已修)
模型把 MASt3R 头注册成 `mast3r_head{1,2}`,但 MASt3R checkpoint 里叫 `downstream_head{1,2}`。
`train.py` 的 `--pretrained` 加载只对 `dec_blocks2→dec_blocks` 做了 key 重映射,**漏了
`downstream_head→mast3r_head`**;`load_state_dict(strict=False)` 把这 144 个头张量静默丢弃 →
`mast3r_head` 停留在随机初始化。随后 `freeze_desc()` 又把它冻结。
→ `desc` 输出 = 随机冻结特征 → `ℒ_descriptor` 无意义(`desc_loss` 卡在 log2≈0.69 不动)。
注意:`output_mode='pts3d+desc24'` 时 `desc` 和 `pts3d` 是**同一个 DPT 头**的输出,
所以"只要 descriptor 不要 downstream head"在结构上做不到 —— 必须加载这个头的权重。

### Bug 2 —— `ℒ_consistency` 根本没跑(❌ 待修,是当前卡点)
`loss_of_one_batch` 里的 RANSAC 一致性块(`enhanced_ransac` → `pose_consistency_loss`)中,
`ransac_active` 和 `pose_consistency_loss` **每个 step 都恒为 0**(训练 log 28–46 epoch 证实)。
失败被一个宽泛的 `except` + `DEBUG_MODE=False` 吞掉了,**静态读代码无法定位**到底是
`enhanced_ransac` 内部抛异常,还是 `'pts_anchor' in locals()` 判断失败 —— 需运行时诊断。

**Bug 2b(就算 2 修好也还坏)**:喂给 RANSAC 的 2D 点 `coords_uv2` 是把 GT 深度的 3D 点
**用预测位姿** `pose_pred_c2_from_c1` 投影出来的(见 `loss.py` 里 `geotrf_torch(...)` →
`project_points_torch(...)`)。那么 PnP(3D, 2D)解出的 `T_solver` ≈ 预测位姿本身 →
`mse(T_solver, T_reg) ≈ 0` → 一致性 loss 即便跑起来也学不到东西。要符合论文,RANSAC 的
2D 对应必须**独立于预测位姿**。此外一致性 loss 代码用的是对 4×4 矩阵的 MSE,论文是 AngularError。

### Bug 3 —— FusionTransformer 学不出东西(❌ 待修)
`compute_far_loss` 里 `consistency_loss = -torch.mean(w_i · sim)`。`w_i` 是
`correspondence_weight_head` 后接 `softmax`,在 ~3.4 万个点上归一化(每个 ≈3e-5)。
用 `mean` → loss ≈ 3e-7;乘 `weight_far=0.02` → 对 total loss 贡献 ≈1e-9 →
FusionTransformer 拿到的梯度 ≈0 → `w_i` 永远停在均匀分布(熵 ≈ ln(N) 顶格)。
论文 Eq.8 是 `sum`(`∑w_i·sim` = sim 的加权平均,O(1) 量级)—— **`mean` 应为 `sum`**。
另外两个问题:① `compute_far_loss` 的 `sim` 用 `desc1[::4]` vs `desc2[::4]` 按**同一 flatten
下标**算 —— 不同视角同一下标不是同一个 3D 点,是**假对应**;② `alpha` 唯一的监督是
`mean((alpha-0.5)²)`,把它死按在 0.5;`smoothness_loss` 还把 `w_i` 往均匀推。

---

## 5. 支撑证据(可复现)

- **训练 log(epoch 28–46)**:`far_alpha_mean`≈0.49998(锁 0.5)、`far_loss`≈-5e-9、
  `far_weights_entropy`≈10.45(= ln(N),即 `w_i` 均匀)、`ransac_active`=0.0、
  `pose_consistency_loss`=0.0、`desc_loss` 0.676→0.670(18 epoch 几乎不动)。
- **`load_state_dict(strict=False)` 模拟**:对 MASt3R ckpt,`missing_keys` 含
  `mast3r_head1`(72)+`mast3r_head2`(72)→ 头没加载。
- **checkpoint 对比**(`/scratch/yihangzu/checkpoints`,逐模块 sum|Δ|):ckpt-28 vs ckpt-46 →
  `enc_blocks`=0、`mast3r_head1/2`=0(逐 bit 没变,即冻结)、`dec_blocks`/`pose_head`/
  `fusion_transformer`≠0(在训练)。
- ckpt-46 的 `mast3r_head1` vs MASt3R `downstream_head1` → **0/72 张量相同** → 从未加载。
- **修复后**:模拟加载 → `mast3r_head` 缺失 **0** 个,72/72 张量与 MASt3R 一致。

复跑这些检查用 `/home/jingxing/miniconda3/envs/reloc3r/bin/python` + `torch.load(..., weights_only=False)`。

---

## 6. 已完成的修改(只在 v3,共 3 个文件)

1. **`train.py`** —— Step 1。在 `if args.pretrained and not args.resume:` 块里,`dec_blocks2`
   重映射之后,新增 `downstream_head{1,2}→mast3r_head{1,2}` 的 key 重映射;加载后用断言确认
   没有 `mast3r_head` key 还缺失,并打印 `>> MASt3R descriptor heads loaded OK`。
   已实测:`mast3r_head` 缺失 0、72/72 与 MASt3R 一致。
2. **`reloc3r/loss.py`** —— Step 2 诊断埋点(注意:**只是埋点,bug 本身没修**)。
   新增 `_ransac_diag()` 辅助函数(`debug_print` 定义之后),把 RANSAC 一致性块的 4 个出口
   (成功 / `locals` 缺失 / 内层异常+traceback / 外层异常+traceback)换成会打印
   `[RANSAC-DIAG] ...` 的诊断,预算 80 次/进程。
3. **`scripts/diag_run.sh`** —— 新建。单卡、全新空 `output_dir` 的诊断启动脚本。

> `git status` 在 v3 会显示 ~13 个 M 文件(`reloc3r/datasets/*`、`mast3r/utils/path_to_dust3r.py`、
> `scripts/train.sh` 等)—— **那些是 v2 原有的未提交改动随复制带过来的,不是本次工作改的**。
> 本次只动了上面这 3 个文件。

---

## 7. 当前卡点 —— 接手后要做的第一件事

**必须先拿到运行时诊断信息**,才能修 Bug 2(Step 2a)。让用户(或你)在 GPU 节点上跑:

```bash
cd /scratch/jingxing/reloc3r_FAR_onlyworkonscannet_v3/reloc3r_FAR_onlyworkonscannet
DIAG_GPU=<空闲GPU号> bash scripts/diag_run.sh 2>&1 | tee /tmp/diag.log
# 出现 ~40 行 [RANSAC-DIAG] 后 Ctrl-C
grep -A25 'RANSAC-DIAG' /tmp/diag.log     # 把这个输出发回来分析
```

看两样东西:① 启动日志里的 `>> MASt3R descriptor heads loaded OK`(确认 Step 1 生效);
② `[RANSAC-DIAG]` 行 —— 它会告诉你 RANSAC 块是走了哪个分支 / 抛了什么异常。
据此修 `enhanced_ransac` / 一致性块(Step 2a)。

---

## 8. 待办(按顺序;对应 TaskList 任务 4–8)

- **任务 4 / Step 2a**:跑 `diag_run.sh`,据 `[RANSAC-DIAG]` 定位并修复 RANSAC 一致性块的
  静默失败。
- **任务 5 / Step 2b**:把 RANSAC 用的 2D 对应改成**与预测位姿无关**(描述子匹配,或 GT 位姿
  投影 —— 取决于论文 Algorithm 1);一致性 loss 由 4×4 MSE 改为 AngularError(Eq.7)。
- **任务 6 / Step 3**:重写 `compute_far_loss` —— `mean`→`sum`、改用真实投影对应、删掉
  `alpha_reg_loss` / `smoothness_loss`,让 FusionTransformer 的 `w_i` 真正被训练。
- **任务 7**:抠出 GeLoc3r 论文(arXiv 2509.23038)的 **Algorithm 1**,确认对应点生成 +
  加权 RANSAC + FusionTransformer 训练方式的细节 —— 任务 5、6 要忠实论文就靠它。
  (本地没装 pdf 解析库;试 `https://arxiv.org/html/2509.23038v2` 的 HTML 版。)
- **任务 8(低优先级)**:清理与论文矛盾的遗留 —— 推理期融合块(`reloc3r_relpose.py` 里
  `if not self.training and 'fusion_alpha' in output1:` 那段)、vestigial 的
  `alpha`/`se3_interpolation`、不在论文里的 `scale_loss`/`cycle_loss`。

建议:Step 2b 和 Step 3 一起、按 Algorithm 1 做成一次对"一致性 loss + 描述子 loss"的
小范围重写,比在坏代码上打补丁干净。

---

## 9. 重要陷阱 / 注意事项

- **Resume 陷阱**:`train.py` 在 `<output_dir>/checkpoint-last.pth` 存在时会自动 resume,
  此时 `if args.pretrained and not args.resume:` 整块被跳过 → **Step 1 的重映射不会执行**。
  跑新实验**必须用全新空的 `--output_dir`**。
- `--freeze_encoder` 这个 flag **同时**会调用 `freeze_desc()`(冻结 `mast3r_head{1,2}`)——
  见 `train.py` 中 `if args.freeze_encoder:` 处。名字有误导性。
- 修复**只对从 epoch 0 重新开始的 run 生效** —— 线上 run 的 checkpoint 已把随机冻结头固化进去,
  resume 改不了。
- 仓库里现成的 `FAR_MODULE_ANALYSIS.md` / `FAR_Technical_Report.md` 是**早于本次工作的旧分析,
  已过时**,不要当真。本文件(HANDOFF.md)才是当前结论。
- 别动 `/scratch/yihangzu/checkpoints`(线上 run)和 v2 目录。
- `scripts/train.sh` 的 `--output_dir`/`--quick_eval_dir` 指向 `/scratch/yihangzu/...`,
  `--pretrained` 指向 v1 目录 —— 跑正式实验前要改。`eval_freq=200` 且 `epochs=200` →
  训练全程不跑验证集,建议调小。

---

## 10. 任务清单对照

| # | 任务 | 状态 |
|---|---|---|
| 1 | 复制代码到隔离的 v3 目录 | ✅ 完成 |
| 2 | Step 1:加载 MASt3R 描述子头权重 | ✅ 完成 |
| 3 | Step 2 诊断埋点 + `diag_run.sh` | ✅ 完成 |
| 4 | Step 2a:诊断并修复 RANSAC 一致性块 | ⏳ 进行中(等诊断输出) |
| 5 | Step 2b:位姿无关的对应 + AngularError loss | 🔲 待办(被 7 阻塞) |
| 6 | Step 3:重写 `compute_far_loss` | 🔲 待办(被 7 阻塞) |
| 7 | 抠出 GeLoc3r Algorithm 1 | 🔲 待办 |
| 8 | 清理 vestigial 的推理期融合 / alpha / scale / cycle | 🔲 待办(低优先级) |
