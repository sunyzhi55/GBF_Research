# GBF · 跨对象专注行为指纹算子

> **Gaze Behavior Fingerprint（GBF）**：一个把注视轨迹映射为窗口级特征的确定性算子，无需个体专注基线、标注或再训练，即可跨对象区分高专注与低专注状态。

---

## 目录

- [简介](#简介)
- [方法流程](#方法流程)
- [代码结构](#代码结构)
- [数据集](#数据集)
- [环境安装](#环境安装)
- [训练与评估](#训练与评估)
- [推理与示例](#推理与示例)
- [实验结果](#实验结果)
- [可视化结果](#可视化结果)
- [示例数据](#示例数据)

---

## 简介

GBF 以普通 RGB 摄像头（30 fps）估计的注视点为输入，将注视点与目标位置之间的偏差序列切分为滑动窗口，在每个窗口上提取时域分布统计量与 Gamma 拟合参数，得到窗口级特征向量 **x_W = [σ, IQR, θ]**（另含辅助量 k）。

- **可区分性**：仅依赖标准注视点几何校准，不使用任何个体专注标签或基线，即可跨被试区分高 / 低专注；
- **紧致性**：同一状态下不同被试的特征聚成紧簇、两态彼此分离，且显著优于随机标签；
- **确定性**：算子入口 `extract_operator()` 无随机过程、不读取标签，同输入恒得同输出；
- **跨数据集验证**：同一算子、同一超参在公开数据集 GAIPAT 上依然成立。

**适用边界**：健康成人、普通 RGB 30 fps、标准注视点几何校准、屏幕动态视觉搜索任务、视频估计注视通道、同分布跨对象泛化。超出该边界（如跨设备、跨场景分布外部署）的有效性尚未验证。

> 说明：GBF 是人为定义的**算子（特征映射）**，不是需要训练的神经网络。需要训练的仅为下游线性 SVM **评估器**，且评估器不属于算子本体。

---

## 方法流程

```mermaid
flowchart LR
    A["原始视频 / JSONL<br/>30 Hz 注视点 + 目标位置"] --> B["逐帧注视偏差<br/>有效帧：confidence ≥ 0.5"]
    B --> C["滑动窗口切分<br/>window=256, stride=128"]
    C --> D["GBF 算子 extract_operator<br/>σ / IQR / θ（+k）"]
    D --> E["z-score 标准化<br/>仅用训练折统计量"]
    E --> F["线性 SVM 评估器<br/>C=1"]
    F --> G["LOSO 留一被试评估"]
```

**特征含义**

| 特征 | 含义 | 估计方式 | 角色 |
|---|---|---|---|
| σ | 窗内注视偏差标准差 | 经验分布统计量 | 核心 |
| IQR | 窗内偏差四分位距 | 经验分布统计量 | 核心 |
| θ | Gamma 分布尺度参数 | 窗内 Gamma MLE 拟合 | 支持 |
| k | Gamma 分布形状参数 | 窗内 Gamma MLE 拟合 | 辅助 |

算子的机读定义见 [`configs/focus_operator.yaml`](configs/focus_operator.yaml)，代码唯一真源为 `src/analysis/focus_operator.py`。

---

## 代码结构

```
ADF_Research/
├── scripts/                     # ★ 活动 GBF 管线（19 个 focus30_*.py + 上游抽取 + 运行器）
│   ├── extract_gamma_params.py         # 上游：JSONL → gamma_params_table.csv + frame_deviations.npz
│   ├── focus30_state_manipulation.py   # 门槛：状态操纵检验 → included_subjects.csv (n=19)
│   ├── focus30_operator_build.py       # 构建算子特征表 → operator_features_n19/n20.csv
│   ├── focus30_compactness.py          # 紧致性 (T2)
│   ├── focus30_feature_ablation.py     # 可区分性·特征消融 + LOSO (T3)
│   ├── focus30_mmd.py                  # ★ MMD 指标对比（偏差距离/GBF特征/面部阴性对照；合并自 3 个旧脚本）
│   ├── focus30_separability.py         # ★ 联合分离性（GBF vs 面部阴性对照置信椭圆；特征轴由代码内全局变量指定）
│   ├── focus30_permutation.py          # 置换检验（方向已修正，T5）
│   ├── focus30_boundary.py             # 边界发现·逐样本失效 (T8；--per-subject-loso-n20 回填 13 号 LOSO)
│   ├── focus30_cross_dataset.py        # 跨数据集 GAIPAT (T10；主网格 256/128，128/64 敏感性，256/256、128/128 非重叠敏感性；被试级宏平均为主 + ≥85% 合格线)
│   ├── focus30_gaze_dynamics.py        # 眼动动态：速度/注视/切换 (T12)
│   ├── focus30_timecourse.py           # 时间进程 (T13)
│   ├── focus30_artifact_control.py     # 头动/眨眼伪迹控制 (T11)
│   ├── focus30_closure_sensitivity.py  # ★ 逐窗无闭眼敏感性 (T11b/D4；EAR 对齐→睁眼帧 σ/IQR 四变体)
│   ├── focus30_validframe_check.py     # ★ 有效帧核查 (D4；闭眼/睁眼分组 坐标有限/偏差分布，本地可跑)
│   ├── focus30_validity.py             # ② 测量效度（--signals-dir 时追加逐帧 confidence 核查表）
│   ├── focus30_eval_metrics.py         # ★ 评估严谨性 (D6-7；GAIPAT 协议核对+混淆矩阵+被试级宏平均/macro CI+cluster bootstrap CI+窗长/非重叠窗敏感性+合格线判定)
│   ├── focus30_main_figures.py         # ★ 4 张主图定稿（消融条形/置换分布/跨数据集对比；紧致椭圆复用 ⑭）
│   ├── focus30_nongaze_control.py      # 非注视阴性对照（通道特异性；仅 facial_landmark_35）
│   ├── focus30_identity_stats.py       # 身份混淆统计（LOSO/混合模型；可选读 DANN ID-Acc）
│   └── focus30_operator_run_all.sh     # 一键运行器（含 n=20 敏感性、13号 LOSO、闭眼/有效帧核查、评估严谨性、GAIPAT 非重叠窗）
├── src/
│   ├── analysis/
│   │   ├── focus_operator.py           # ★ 算子唯一真源：v1.0 冻结契约（OPERATOR_CORE/SUPPORT/AUX/EXCLUDED）+ extract_operator() 确定性入口 + window_time_features() 原子估计器 + 特征组/窗口/频域/d_alert
│   │   ├── focus_closure.py            # ★ 闭眼纯函数：EAR→occlusion 闭眼判定（corr 0.978 vs perclos_50）、±1 帧对齐、逐窗闭眼特征、有效帧核查（validity/deviation 两口径）
│   │   ├── focus_eval.py               # ★ 评估严谨性纯函数：被试级宏平均/中位/AUC（主）+ macro bootstrap CI、池化混淆矩阵 + cluster bootstrap CI（辅）、窗网格特征重建（复用 extract_operator）
│   │   ├── focus_compactness.py        # 紧致性纯函数（Fisher/轮廓/LOSO落簇/窗口级 vs 随机 + **被试级标签互换置换**）
│   │   ├── focus_mmd.py                # ★ MMD 纯函数（intra/inter/separability）
│   │   ├── focus_separability.py       # ★ 联合分离性纯函数（复用 stats_tests 椭圆/SR 数学）
│   │   ├── focus_raw.py                # ★ 原始逐窗加载（偏差距离 + 面部阴性对照），MMD/分离性共用
│   │   ├── focus_freq.py               # Welch/频带纯函数（供算子频域特征）
│   │   ├── focus_stats.py              # 统计：多重比较/混合模型/分半信度/被试级调节
│   │   ├── gamma_window.py             # 共享：滑窗 + Gamma MLE + window_iqr + 面部逐帧/逐窗抽取
│   │   ├── nature_style.py             # 共享：作图风格
│   │   ├── fft_features.py             # 共享：paired_delta_summary（阴性对照/补充用）
│   │   ├── stats_tests.py              # 共享统计库（置信椭圆/SR/Hotelling；活动分离性 + 补充 H1/H2 共用）
│   │   └── figures.py / delta_framework.py / txt_adapter.py
│   │                                    # 补充材料支撑库（plan-v3 作图/Δ框架；见 §8）
│   └── data/
│       ├── io.py                       # 共享：discover_sequences / iter_jsonl / parse_points
│       └── features.py                 # 共享：nearest_target_distance / compute_gbf_features
├── configs/focus_operator.yaml         # ★ 算子机读定义（仅 window/bands/spectral_vector_band/d_alert.k 被代码消费；features 段为 v1.0 冻结口径声明）
├── docs/                               # ⚠ 当前被 .gitignore 忽略（docs/），如需入库请调整 .gitignore
│   ├── focus_operator_spec.md          # 算子 v1.0 正式规范（1 页定义，已按 20261016 反馈冻结）
│   ├── preregistration_revision.md     # 预注册修订与术语统一（疲劳→专注/H2 证伪/几何 vs 专注校准）
│   └── reproducibility_checklist.md    # 可复现材料清单（含数据可用性声明模板、待补项）
├── tests/                              # 活动测试：test_focus_{operator,freq,stats,mmd,separability,compactness,closure,eval} + test_loso_subject_level + features 等（132 passed）
├── outputs/                            # 结果产物（⓪ 抽取产物 + focus30_n19/ 各实验目录；完整对照见 §7；.gitignore 忽略）
├── supplementary/                      # ◇ 被证伪的频域机制材料（保留、不进主线；见 §8）
├── mock/                               # 开发用模拟数据生成器（本地无真数据时冒烟测试）
├── legacy/                             # ▣ 归档的深度学习 track
├── requirements.txt                    # 活动依赖（legacy 的 torch/mamba 已注释）
└── README_GBF.md                       # 本文件
```

---

## 数据集

### FatigueGuard（自建）

自建屏幕视觉搜索任务数据集，采用笔记本前置 RGB 摄像头（30 fps，1920×1080）采集，包含高专注（`alert`）与低专注（`fatigue`）两种状态。主分析纳入 **19 名**健康成人（1 名被试因状态操纵检验未通过而剔除，全样本 n=20 仅用于敏感性分析）。

由于原始数据包含人脸与个人生物特征，暂不公开，仅在去标识化与伦理审批前提下提供受控访问。

- 数据申请 / 访问方式：`TODO`
- 数据可用性声明模板：见 `docs/reproducibility_checklist.md`

### GAIPAT（公开）

公开注视与注意力数据集，共 **62 名被试、722 个试次**，覆盖不同人群、任务、构念与测量单位。标签映射规则：`1` = 专注（对应高专注）、`0` = 分心（对应低专注）、`2/3` 丢弃。

- 数据集来源链接：`TODO`
- 论文引用：`TODO`

### 训练 / 验证集拆分原则

本项目**不做随机样本划分**，而是采用 **LOSO（Leave-One-Subject-Out，留一被试）** 协议：

1. 共 K 折（FatigueGuard K=19，GAIPAT K=62），每折取 1 名被试作为测试集，其余被试作为训练集；
2. z-score 标准化统计量、SVM 权重与类别质心**只在训练折内估计**，杜绝标签泄漏；
3. 测试被试仅使用自身的标准几何校准，不使用任何专注标签、个体基线或再训练；
4. 所有跨被试统计推断（p 值、置换检验、置信区间）一律以**被试**为分析单元，窗口仅作为算子的输出 / 描述单元，避免伪重复。
5. **LOSO 主准确率的统计单元（导师 20261120）：被试级宏平均为主、池化窗级为辅。**主表报告每被试 LOSO 准确率的等权宏平均 / 中位数与宏平均 AUC（SVM 决策分数），回答"新被试的平均表现"；池化窗级准确率保留为辅助口径——窗重叠会使窗数多的被试权重偏大。主统计量配套 macro bootstrap 95% CI（均匀重采样被试准确率），池化口径配套被试级 cluster bootstrap CI。另以 stride=window 的**非重叠窗**网格做敏感性对照。合格线按被试级宏平均判定：GAIPAT time ≥85%；FatigueGuard time 较池化 83.7% 下降不超过 5pp（即 ≥78.7%）。

---

## 环境安装

```bash
git clone <repo_url>
cd <repo_dir>

pip install -r requirements.txt
```

核心依赖：`numpy`、`scipy`、`scikit-learn`、`pandas`、`matplotlib`、`pyyaml`、`tqdm`、`pytest`；`statsmodels` 为可选项（缺失时混合模型自动回退到被试内估计量）。

---

## 训练与评估

### 参数设置

| 参数 | 取值 | 说明 |
|---|---|---|
| 采样率 fs | 30 Hz | 视频估计注视通道 |
| 有效帧条件 | confidence ≥ 0.5 且坐标有限 | 无效帧不参与窗统计 |
| 窗长 / 步长 | 256 / 128 | 主分析网格 |
| 敏感性网格 | 128 / 64、512 / 256；非重叠 128 / 128、256 / 256、512 / 512 | 窗长敏感性 + 非重叠窗敏感性（stride=window） |
| 算子输出 | σ, IQR, θ（+k 辅助） | 确定性特征映射 |
| 评估器 | 线性 SVM，C = 1 | 非算子本体 |
| 标准化 | z-score（训练折内估计） | 防止数据泄漏 |
| 验证协议 | LOSO 留一被试 | 见数据集一节 |
| 随机种子 | 42 | 抽取与可复现实验固定 |
| 置换次数 | 10 000 | 置换检验 |

### 训练步骤

**方式一：一键运行整条管线（推荐）**

```bash
bash scripts/focus30_operator_run_all.sh \
    <FATIGUEGUARD_JSONL_ROOT> \
    <EYE_METRICS_CSV> \
    <GAIPAT_JSONL_ROOT>
```

可选环境变量：`RUN_EXTRACT=true`（先执行上游抽取）、`SKIP_CROSS=true`（跳过跨数据集实验）、`EXTRACT=<抽取产物目录>`、`EYE_SIGNALS=<逐帧眼开度信号目录>`。

**方式二：分步执行**

```bash
# 1. 上游抽取：JSONL → 逐窗参数表与逐帧偏差
python scripts/extract_gamma_params.py \
    --data-root <JSONL_ROOT> \
    --output-dir outputs/core_experiment/extraction \
    --seed 42

# 2. 状态操纵检验：产出被试纳入名单 included_subjects.csv
#    具体参数见：python scripts/focus30_state_manipulation.py --help

# 3. 构建算子窗口特征表
python scripts/focus30_operator_build.py \
    --results-dir outputs/core_experiment/extraction \
    --include-csv outputs/focus30_n19/state_manipulation/included_subjects.csv \
    --output-dir outputs/focus30_n19/operator

# 4. 特征消融 + LOSO 评估
#    具体参数见：python scripts/focus30_feature_ablation.py --help

# 5. 生成主图
python scripts/focus30_main_figures.py \
    --base outputs/focus30_n19 \
    --output-dir outputs/focus30_n19/figures
```

---

## 推理与示例

### 算子调用（最小示例）

```python
import numpy as np
from src.analysis.focus_operator import extract_operator

# 1) 准备逐帧注视偏差（像素）与有效帧标记
#    deviation: shape = (n_frames,)
#    valid:     confidence >= 0.5 且坐标有限的帧取 True
deviation = np.load("examples/deviation.npy")
valid = np.ones(deviation.shape, dtype=bool)

# 2) 调用 GBF 算子：确定性映射，无随机过程、不读取标签
features = extract_operator(
    deviation, valid,
    fs=30, window=256, stride=128,
)
# features.shape = (n_windows, 3)，列依次为 σ、IQR、θ
```

### 完整推理（算子 + 评估器）

```python
import joblib

# 3) 线性 SVM 评估器给出状态预测（评估器非算子本体）
#    模型文件待发布，见下文“模型获取”
bundle = joblib.load("checkpoints/gbf_svm_loso.joblib")
scaler, clf = bundle["scaler"], bundle["clf"]

z = scaler.transform(features)
pred = clf.predict(z)
# pred: 'alert'   → 高专注
#       'fatigue' → 低专注
```

---

## 实验结果

### 表 1 · FatigueGuard 跨被试结果（n=19，LOSO，all 模式）

> 统计单元：**被试级宏平均为主、池化窗级为辅**（见"训练 / 验证集拆分原则"第 5 条）。被试级数值为 20261120 服务器实测（`subj_macro_acc / subj_median_acc / subj_macro_auc` 列）；宏平均 95% CI（macro bootstrap）：all [82.5, 88.8]、time [80.1, 87.4]、σ [74.4, 82.1]。池化列为同 run 实测，保留作辅助口径。

| 特征 / 特征组 | 被试级宏平均（主） | 被试级中位（主） | 宏平均 AUC（主） | 池化窗级（辅） | 池化 95% CI（辅） |
|---|---|---|---|---|---|
| 全部特征（all） | 85.7% | 88.1% | 0.947 | 85.7% | [82.5%, 88.8%] |
| 算子输出 time（σ, IQR, θ, k） | 83.7%（合格线 ≥78.7%，达标） | 85.6% | 0.937 | 83.7% | [80.1%, 87.4%] |
| σ（单特征） | 78.2% | 77.0% | 0.873 | 78.2% | [74.4%, 82.1%] |
| IQR（单特征） | 69.0% | 68.7% | 0.780 | 69.0% | [64.7%, 73.3%] |
| θ（单特征） | 63.1% | 63.3% | 0.696 | 63.1% | [58.8%, 67.9%] |
| k（单特征） | 53.1% | 52.9% | 0.598 | 53.1% | [49.7%, 57.0%] |
| 归一化谱形 norm_spectral | 56.8% | 55.0% | 0.592 | 56.8% | [53.2%, 60.3%] |
| d_alert_norm | 57.9% | 58.3% | 0.614 | 57.8% | [54.4%, 61.1%] |

### 表 2 · GAIPAT 跨数据集结果（62 被试）

> 合格线（导师 20261120）：**time 被试级宏平均 ≥85% → 实测 92.6%，达标**（macro CI [88.6, 95.8]，下限亦 ≥85%）。原 94.7% 为池化窗级点估计（辅），保留对照。宏平均 AUC 按 46/62 名两类齐全被试计算。256/256 与 256/128 逐行一致：GAIPAT 试次约 256 帧、每试次约 1 窗，主网格事实上已非重叠。

| 窗口网格 | 特征 | 被试级宏平均（主） | 被试级中位（主） | 宏平均 AUC（主） | 池化窗级（辅） | 池化 95% CI（辅） | 窗口数 |
|---|---|---|---|---|---|---|---|
| 256 / 128（主网格） | time | **92.6%**（合格线 ≥85%，达标） | 95.6% | 0.991 | **94.7%** | [93.4%, 96.0%] | 721 |
| 256 / 128 | σ | 91.9% | 100.0% | 0.989 | 94.9% | [93.3%, 96.3%] | 721 |
| 128 / 64（敏感性） | time | 83.5% | 84.5% | 0.920 | 84.3% | [82.3%, 86.1%] | 2156 |
| 128 / 64 | σ | 79.9% | 82.1% | 0.878 | 81.2% | [79.2%, 83.2%] | 2156 |
| 256 / 256（非重叠敏感性） | time | 92.6% | 95.6% | 0.991 | 94.7% | [93.4%, 96.0%] | 721 |
| 128 / 128（非重叠敏感性） | time | 78.8% | 81.3% | 0.901 | 81.7% | [79.5%, 83.9%] | 1439 |

### 表 3 · 紧致性与稳定性汇总（FatigueGuard）

| 指标 | 结果 |
|---|---|
| LOSO 质心落簇率（all / time / σ） | 76.5% / 73.3% / 76.9% |
| 被试级分离度 SR（all / easy / hard） | 3.70 / 3.04 / 4.32 |
| 窗长敏感性 time LOSO（128-64 / 256-128 / 512-256） | 80.7% / 83.7% / 85.2% |

> 置信区间口径：主统计量（被试级宏平均）配 macro bootstrap 95% CI（均匀重采样被试准确率）；池化窗级（辅）配被试级 cluster bootstrap 95% CI。窗长敏感性含非重叠窗对照（stride=window，`eval_window_sensitivity.csv` 的 `overlap=False` 行）。近随机水平的特征（k、归一化谱形、d_alert_norm）不携带独立跨对象信息，已排除在算子核心之外。

---

## 可视化结果

图片可由对应脚本生成后放入 `docs/figures/`，当前为待补充状态。

| 图 | 内容 | 生成脚本 | 路径 |
|---|---|---|---|
| 图 1 | 特征消融条形图 | `focus30_main_figures.py` | `docs/figures/fig1_ablation_bars.png` |
| 图 2 | 联合分离性置信椭圆（σ-IQR，高 / 低专注 + 面部阴性对照） | `focus30_separability.py` | `docs/figures/separability_ellipses_all.png` |
| 图 3 | 置换检验零分布 | `focus30_main_figures.py` | `docs/figures/fig3_permutation_dist.png` |
| 图 4 | 跨数据集对比 | `focus30_main_figures.py` | `docs/figures/fig4_cross_dataset.png` |
| 图 5 | 时间进程中位轨迹 | `focus30_timecourse.py` | `docs/figures/fig_timecourse_trajectory.png` |

<!-- 图片补充后可直接取消注释并展示：
![特征消融](docs/figures/fig1_ablation_bars.png)
![分离性椭圆](docs/figures/separability_ellipses_all.png)
![置换分布](docs/figures/fig3_permutation_dist.png)
![跨数据集对比](docs/figures/fig4_cross_dataset.png)
![时间进程](docs/figures/fig_timecourse_trajectory.png)
-->

---

## 示例数据

真实 FatigueGuard 数据涉及隐私、暂不公开；在没有真实数据时，可使用仓库内置的模拟数据生成器获得 schema 一致的示例 JSONL，用于跑通管线与可视化流程：

```bash
python mock/make_mock_fatigueguard.py \
    --output-dir /tmp/mock_fg \
    --n-subjects 6
```

面向推理的最小示例数据（逐帧偏差文件、可视化示例序列）：

- 示例数据包下载：`TODO`（计划随 GitHub Release 发布）
- 可视化结果对应的示例数据集：`TODO`

---

