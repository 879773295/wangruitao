# predict_single.py — 单条数据推理脚本 使用说明

`predict_single.py` 用于**单条数据推理测试**：输入一条数据（npz 测试集索引 / wav 文件），
输出**真实标签**与**预测标签**、置信度和各类概率。

一条命令兼容当前**所有模型和输入格式**，checkpoint 类型、模型结构、类别数全部自动识别。

---

## 1. 环境要求

```bash
conda activate patchmix_torch201    # torch 2.0.1+cu118（勿升级，2.2 会掉分）
pip install transformers librosa   # 其余依赖训练环境已含
```

离线环境加前缀 `HF_HUB_OFFLINE=1`（AST 权重已缓存）。

> 脚本位于仓库根目录，任意工作目录均可运行；`--npz` 建议写相对仓库根的路径。

---

## 2. 快速开始

```bash
# 从 npz 测试集取第 42 条（真实标签自动读出）
python predict_single.py --ckpt sam_bandaware/checkpoints/full/best_model.pth \
    --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 42
```

输出：

```
加载 checkpoint: sam_bandaware/checkpoints/full/best_model.pth
模型:      CustomASTBandAware(4类)
格式:      裸 state_dict

==============================================================
输入:      icbhi_ast_16k_8s_metadata.npz test[42]   (8.0s @16kHz)
--------------------------------------------------------------
真实标签:  2 (Wheeze)
预测标签:  2 (Wheeze)   ✅ 正确
置信度:   91.32%
各类概率:
  Normal             1.21%  █
  Crackle            5.13%  █
  Wheeze            91.32%  ██████████████████
  Both               2.34%  █
==============================================================
```

---

## 3. 命令行参数

| 参数 | 必填 | 说明 |
|---|---|---|
| `--ckpt PATH` | ✅ | checkpoint 路径，两种格式自动识别（见第 4 节） |
| `--npz FILE --index N[,M,…]` | 二选一 | 指定批量测试：从预处理 npz 取指定样本；支持 `42` / `0,5,100` / `0-9` / `10-19,42` |
| `--random N` | 二选一 | 随机批量测试：从 npz 的 split 中随机抽取 N 条（与 `--index` 二选一） |
| `--seed S` | | 随机批量测试的随机种子（默认 0，可复现） |
| `--split test\|train` | | npz 取 test 还是 train 部分（默认 test） |
| `--wav FILE` | 二选一 | 任意 wav 文件（自动 16k 重采样 + 8 秒整形） |
| `--true-label N` | | wav 模式手动指定真实标签（可选） |
| `--class-names a b c …` | | 覆盖类别名（默认按类别数自动选择） |
| `--device cuda\|cpu` | | 默认自动（有 GPU 用 cuda） |
| `--no_full_eval` | | 跳过全测试集指标评估（`--npz` 模式默认自动评估整个 split 输出 Sp/Se/Score） |

---

## 3. 支持的 checkpoint 格式（自动识别）

| 格式 | 来源 | 识别方式 |
|---|---|---|
| **裸 state_dict** | `sam_bandaware`、`sam_original_sprsound`、`sam_bandaware_sprsound` 系列 | 状态字典直接是权重 |
| **main.py 字典包** | `save/` 下 ICBHI Patch-Mix 系列（ast/ast_fbe/ast_cnn_dual/ast_bandaware/ssast…） | 含 `args`、`model` 键 |

裸 state_dict 会进一步自动推断：

- **类别数**：由 `classifier` 权重形状得出（4 / 5 / 7 类均支持）
- **是否四模块模型**：含 `band_importance_estimator` 键 → CustomASTBandAware，否则 CustomAST
- **Band MLP 隐藏层**：由权重形状推断，任意 ratio 均可加载

加载严格校验（strict），键名不匹配会明确报错，不会静默丢权重。

## 4. 支持的输入格式

### 4.1 npz 测试集取样（推荐，含真实标签）

```bash
python predict_single.py --ckpt <ckpt> \
    --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 42
```

三个预处理 npz 均可用：

| npz | 数据集 | 类别 |
|---|---|---|
| `sam_bandaware/icbhi_ast_16k_8s_metadata.npz` | ICBHI | 4 类（Normal/Crackle/Wheeze/Both） |
| `sam_original_sprsound/sprsound_event_7class.npz` | SPRSound 事件级 | 7 类 |
| `sam_bandaware_sprsound/sprsound_data.npz` | SPRSound 记录级 | 5 类（Normal/DAS/CAS/CAS&DAS/Poor Quality） |

main.py 格式的 checkpoint 也可以配 npz（ICBHI 波形经 fbank 流水线送入）。

> `--npz` 模式结尾会自动对整个 split 跑一遍全测试集评估，输出 Sp/Se/Score
> （单条样本本身算不出这些指标）；全量推理约 1 分钟，可用 `--no_full_eval` 跳过。

### 4.2 wav 文件

```bash
python predict_single.py --ckpt <ckpt> --wav test.wav --true-label 2
```

任意 wav：自动重采样 16kHz，过长截断、过短循环补齐到 8 秒（与训练预处理一致）。
真实标签可省略（显示"未知"）。

### 4.3 指定批量测试（`--index`）

用索引指定要测哪些样本，支持单条、逗号列表、区间、混合：

```bash
# 单条
python predict_single.py --ckpt <ckpt> --npz <file>.npz --index 42
# 逗号列表
python predict_single.py --ckpt <ckpt> --npz <file>.npz --index 0,5,100
# 区间（0~9 共 10 条）
python predict_single.py --ckpt <ckpt> --npz <file>.npz --index 0-9
# 混合：0~4、42、100~105
python predict_single.py --ckpt <ckpt> --npz <file>.npz --index 0-4,42,100-105
```

> 终端会打印：`测试方式: 指定批量测试：--index 0-9（10 条）`

### 4.4 随机批量测试（`--random N`）

从 npz 的 split（默认 test）中**随机抽取 N 条**（不放回抽样），便于快速估算模型性能：

```bash
# 随机抽 50 条，seed 默认 0（同一 seed 结果可复现）
python predict_single.py --ckpt <ckpt> --npz <file>.npz --random 50
# 指定随机种子
python predict_single.py --ckpt <ckpt> --npz <file>.npz --random 50 --seed 42
# 随机抽 100 条，并跳过全测试集评估（只跑抽样的 100 条，快）
python predict_single.py --ckpt <ckpt> --npz <file>.npz --random 100 --no_full_eval
```

> 终端会打印：`测试方式: 随机批量测试：从 test 随机抽取 50/2756 条 (seed=0)`
>
> `--random` 与 `--index` 互斥（同时给出会报错），二选一。
> 随机抽出的样本按索引升序输出；抽样数的上限是 split 总样本数。

---

## 5. 各模型完整示例

```bash
# ① ICBHI 4 类 — 四模块模型（BandAware）
python predict_single.py --ckpt sam_bandaware/checkpoints/full/best_model.pth \
    --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 42

# ② ICBHI 4 类 — 纯 SAM 基线（plain CustomAST）
python predict_single.py --ckpt sam_bandaware/checkpoints/ablation_baseline/best_model.pth \
    --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 0,1,2

# ③ SPRSound 7 类
python predict_single.py --ckpt sam_original_sprsound/checkpoints/abl_full/best_model.pth \
    --npz sam_original_sprsound/sprsound_event_7class.npz --index 100

# ④ SPRSound 5 类
python predict_single.py --ckpt sam_bandaware_sprsound/checkpoints/full/best_model.pth \
    --npz sam_bandaware_sprsound/sprsound_data.npz --index 3

# ⑤ main.py 字典包格式（save/ 系列）
python predict_single.py --ckpt save/icbhi_ast_patchmix_cl_torch201_seed1/best.pth \
    --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 0

# ⑥ wav 文件
python predict_single.py --ckpt <ckpt> --wav test.wav --true-label 2
```

---

## 6. 输出说明

| 项 | 含义 |
|---|---|
| 模型 | 模型结构与类别数（自动识别结果） |
| 格式 | checkpoint 格式（裸 state_dict / main.py 字典包） |
| 真实标签 | 来自 npz `y_test`（或 `--true-label`）；2 类模型自动折叠 4 类标签并标注 |
| 预测标签 | 概率最大的类别，✅/❌ 标记对错 |
| 置信度 | 预测类别的 softmax 概率 |
| 各类概率 | 全部类别的概率条形图 |

结尾输出两块汇总：

**① 选中样本汇总**

```
==============================================================
选中样本: 1/1 正确  (Acc 100.00%)
```

选中样本里同时包含正常和异常样本时，还会附加该子集的 Sp/Se/Score；
只有单一类别（例如只选了一条异常样本）时不打印（该子集指标无定义）。

**② 全测试集指标（`--npz` 模式自动执行，与 `evaluate.py` 同口径）**

对整个 split（如 ICBHI `X_test` 2756 条）批量推理后输出：

```
==============================================================
全测试集评估: icbhi_ast_16k_8s_metadata.npz test  (批量推理中...)
样本数: 2756    Acc: 40.71%
S_p (shared):          23.62%
S_e 4-class exact:     63.64%   Score(4c):  43.63%
S_e 2-class abnormal:  92.52%   Score(2c):  58.07%
```

> 单条样本无法算 Sp/Se/Score（缺少另一类样本），所以 `--npz` 模式会自动跑一遍
> 全测试集来给出真实指标。不想等（全量推理约 1 分钟）可加 `--no_full_eval` 跳过。

| 指标 | 含义 |
|---|---|
| `S_p` | 正常样本被判为 Normal 的比例（正常类召回） |
| `S_e(4c)` | 异常样本**精确命中**原异常类（Patch-Mix Eq.1） |
| `S_e(2c)` | 异常样本被判成**任一异常类**即命中（2-class 折叠） |
| `Score(2c/4c)` | `(S_p + S_e) / 2` |
| `Acc` | 全部样本正确率 |

2 类模型只输出单口径 `S_e / Score`；wav 模式无全测试集，只输出选中样本 Acc。

---

## 7. 常见问题

**Q: 报 `Unexpected key(s) … band_importance_estimator.*`？**
A: 用其他脚本加载时报的错——checkpoint 是四模块模型。本脚本已自动识别，直接用即可。

**Q: Windows 控制台报 `UnicodeEncodeError: 'gbk' codec…`？**
A: 脚本已强制 UTF-8 输出；仍报错则设环境变量 `PYTHONIOENCODING=utf-8`。

**Q: `from_pretrained` 联网下载失败？**
A: 命令前加 `HF_HUB_OFFLINE=1`（权重已缓存）。

**Q: wav 模式没有真实标签？**
A: 不传 `--true-label` 即可，会显示"未知"，仍输出预测结果。

**Q: 真实标签显示折叠提示？**
A: 2 类模型（normal/abnormal）会把 4 类标签折叠（>0 → 1），括号里注明原值。

---

## 8. 相关文件

```
patch-mix_contrastive_learning/predict_single.py            # 本脚本
patch-mix_contrastive_learning/predict_single_使用说明.md    # 本说明
```
