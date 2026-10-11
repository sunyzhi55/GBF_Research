# GBF · 跨对象专注行为指纹算子 — 项目说明

> 本文件是**当前主线**（算子范式）的项目说明，与原 `README.md`（早期 ADFNet 深度学习方案）并存、不覆盖。
> 原始 `README.md` 描述的是已归档到 `legacy/` 的深度模型 track，仅作历史留存。

---

## 1. 项目概述

**核心主张**：在明确边界内（健康成人、普通 RGB 30 fps、标准注视点几何校准、屏幕动态视觉搜索、视频估计注视通道、同分布跨对象泛化），我们构建了一个基于目光轨迹的**跨对象专注行为指纹算子**——**Gaze Behavior Fingerprint（GBF）**。该算子把注视轨迹映射为窗口级特征，具备：

- **可区分性（discriminability）**：仅用标准几何校准、**不用**个体专注基线/标注/再训练，即可跨对象区分高专注 vs 低专注；
- **紧致性（compactness）**：同一状态下不同对象的特征聚成紧簇，两态彼此分离，且优于随机标签。

**验证数据**：自建 **FatigueGuard**（主分析 n=19，排除状态操纵未过的 13 号；n=20 敏感性另存）+ 公开 **GAIPAT**（62 被试 / 722 试次，跨人群/任务/构念/单位）。

**范式说明**：GBF 是一个**算子**（人为定义、可计算的特征映射），研究问题是"它是否良定义、可区分、紧致、稳定、边界在哪、有无独立增量"，**不是**"为什么存在"。原"频域重分配"机制假说已被数据**证伪**，降级为补充材料（见 §8）。

**分析层级约定**：窗口是**算子输出/描述**单元；一切**跨被试推断**（p 值、置换、检验）以**被试**为单元（伪重复控制）。每个实验的具体单元（被试级 / 窗口级 / 混合）在 §5.1 总表与 §5.2 各条中以「单元」标注。

---

## 2. 术语映射（新旧命名对照）

| 旧命名 | 新命名（本文/论文） | 说明 |
|---|---|---|
| ADF（Attention Deviation Feature） | **GBF**（Gaze Behavior Fingerprint） | 同一注视偏差特征，概念升级并重命名 |
| `focus30_*` / `focus_*`（文件名） | ≡ GBF 管线 | 文件名保留 `focus30`/`focus` 前缀，文档统一用 GBF |
| alert / fatigue（内部状态码） | **high-focus / low-focus**（高/低专注） | `state` 列取值 `alert`=高专注、`fatigue`=低专注 |
| 疲劳状态 | 专注程度 | 不区分"不专注"与"疲劳"类型 |
| 免校准 | 免**个体专注**基线/标注/再训练 | **仍需**标准注视点几何校准 |

---

## 3. 仓库结构

```
ADF_Research/
├── scripts/                     # ★ 活动 GBF 管线（14 个 focus30_*.py + 上游抽取 + 运行器）
│   ├── extract_gamma_params.py         # 上游：JSONL → gamma_params_table.csv + frame_deviations.npz
│   ├── focus30_state_manipulation.py   # 门槛：状态操纵检验 → included_subjects.csv (n=19)
│   ├── focus30_operator_build.py       # 构建算子特征表 → operator_features_n19/n20.csv
│   ├── focus30_compactness.py          # 紧致性 (T2)
│   ├── focus30_feature_ablation.py     # 可区分性·特征消融 + LOSO (T3)
│   ├── focus30_mmd.py                  # ★ MMD 指标对比（偏差距离/GBF特征/面部阴性对照；合并自 3 个旧脚本）
│   ├── focus30_separability.py         # ★ 联合分离性（GBF vs 面部阴性对照置信椭圆；特征轴由代码内全局变量指定）
│   ├── focus30_permutation.py          # 置换检验（方向已修正，T5）
│   ├── focus30_boundary.py             # 边界发现·逐样本失效 (T8)
│   ├── focus30_cross_dataset.py        # 跨数据集 GAIPAT (T10)
│   ├── focus30_gaze_dynamics.py        # 眼动动态：速度/注视/切换 (T12)
│   ├── focus30_timecourse.py           # 时间进程 (T13)
│   ├── focus30_artifact_control.py     # 头动/眨眼伪迹控制 (T11)
│   ├── focus30_nongaze_control.py      # 非注视阴性对照（通道特异性；仅 facial_landmark_35）
│   ├── focus30_identity_stats.py       # 身份混淆统计（LOSO/混合模型；可选读 DANN ID-Acc）
│   └── focus30_operator_run_all.sh     # 一键运行器
├── src/
│   ├── analysis/
│   │   ├── focus_operator.py           # ★ 算子唯一真源：特征组/窗口/频域/d_alert
│   │   ├── focus_compactness.py        # 紧致性纯函数（Fisher/轮廓/LOSO落簇/vs随机）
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
├── configs/focus_operator.yaml         # ★ 算子机读定义（仅 window/bands/spectral_vector_band/d_alert.k 被代码消费，其余为声明性文档）
├── docs/
│   ├── focus_operator_spec.md          # 算子正式规范（1 页定义）
│   └── reproducibility_checklist.md    # 可复现材料清单（含待补项）
├── tests/                              # 活动测试：test_focus_{operator,freq,stats,mmd,separability} + features 等
├── outputs/                            # 结果产物（⓪ 抽取产物 + focus30_n19/ 各实验目录；完整对照见 §7）
├── supplementary/                      # ◇ 被证伪的频域机制材料（保留、不进主线；见 §8）
├── mock/                               # 开发用模拟数据生成器（本地无真数据时冒烟测试）
├── legacy/                             # ▣ 归档的深度学习 track（冻结，不接入导入；见 §9）
├── requirements.txt                    # 活动依赖（legacy 的 torch/mamba 已注释）
├── README_GBF.md                       # 本文件
└── （实验报告_算子范式_跨对象专注指纹_20260929.md：当前结果报告为外部文档，未入库本仓库）
```

图例：★=算子核心　◇=补充/证伪　▣=归档冻结

---

## 4. 算子定义（GBF）

机读定义见 `configs/focus_operator.yaml`，正式规范见 `docs/focus_operator_spec.md`，代码真源 `src/analysis/focus_operator.py`。

- **输入**：逐帧注视点、目标位置、有效帧标记（30 Hz 视频估计）。
- **窗口**：size=256、stride=128（与 Gamma 表同网格）。
- **输出**：窗口级特征向量 / 连续专注稳定性分数（非硬分类）。
- **特征组**：
  - `time`（**核心**）：`sigma`(σ)、`iqr`、`theta`(θ)、`k` —— σ/IQR 为主、θ 支持、k 辅助；
  - `freq_abs`：`abs_ULF/LF/MF/TOTAL/NOISE`（单窗周期图频带绝对功率）；
  - `freq_frac`：`LF_frac`、`MF_frac`（归一化谱形）；
  - `d_alert`：`d_alert_abs`、`d_alert_norm`（到最近高专注聚类中心的距离，abs/norm 拆解）；
  - `dynamics`（可选）：`eye_vel_med`、`fixation_dur_med`、`switch_rate`。
- **跨对象机制**：LOSO（留一被试），测试被试仅用自身几何校准，**不用**专注标签。
- **核心特征锁定**：σ、IQR（主）+ θ（支持）+ k（辅助）。
- **明确排除**：归一化谱形（`LF_frac/MF_frac`）、`d_alert_norm`（LOSO≈随机，无独立跨对象信息）。
- **`d_alert_abs`**：可作辅助标量，但**等价于整体幅度**，不声称独立增量。

> **方法学一致性说明**：σ、IQR 是直接由窗内样本计算的**经验分布统计量**；θ、k 是 **Gamma 分布 MLE 拟合参数**。二者估计方法不同源，**不宜**放进同一个联合统计量（如 2D 联合椭圆）。因此涉及"联合可视化"的分析默认只用同族的 `[σ, IQR]`；θ/k 作为敏感性选项单列。

---

## 5. 实验总览：数据流、对照总表与逐实验说明

### 5.0 数据流（谁读什么、产出什么）

```
FatigueGuard JSONL ──extract_gamma_params.py(⓪)──▶ outputs/core_experiment/extraction/
                                        │            gamma_params_table.csv / frame_deviations.npz / ...
eye_metrics_by_condition.csv ───────────┼──focus30_state_manipulation.py(①)──▶ state_manipulation/  ← 主分析门槛(n=19)
                                        │                        │ included_subjects.csv
                                        ▼                        ▼
                    focus30_operator_build.py(②③④⑤⑥⑦⑧⑨的统一输入)
                                        │
                                        ▼  operator/operator_features_n19.csv + _n20.csv
   ┌─────────────┬─────────────┬───────┴────┬─────────────┬──────────────┐
   ▼             ▼             ▼            ▼             ▼              ▼
 compactness  ablation   permutation      mmd        separability     boundary
   (④)          (③)          (⑥)          (⑤)           (⑭)            (⑦)◀─ablation+state_manipulation
   ▲             ▲                                         ▲
   │             │                                         │
 GAIPAT JSONL ──focus30_cross_dataset.py(⑬)                │
 FatigueGuard JSONL（可选，追加 deviation/facial 表征）──────┘（mmd/separability 亦可选读原始 JSONL）

 FatigueGuard JSONL ──focus30_validity.py(②)、focus30_nongaze_control.py(⑨)、focus30_gaze_dynamics.py(⑫)
 extraction/ ────────focus30_timecourse.py(⑪)
 eye_metrics CSV + operator_n20 ──focus30_artifact_control.py(⑧)
 extraction/ (+frequency 可选 +dann 可选) ──focus30_identity_stats.py(⑩)
```

### 5.1 实验 ↔ 脚本 ↔ 输出目录 对照总表

| 编号 | 实验 | 脚本（scripts/） | 输出目录（outputs/） | 证据链角色 | 分析单元 |
|---|---|---|---|---|---|
| ⓪ | 上游抽取（非实验，公共前置） | `extract_gamma_params.py` | `core_experiment/extraction/` | 全管线统一输入 | 窗口级（产物单元） |
| ① | 状态操纵检验（门槛） | `focus30_state_manipulation.py` | `focus30_n19/state_manipulation/` | 数据可信前提 → n=19 | **被试级** |
| ② | 视频眼动估计效度 | `focus30_validity.py` | `focus30_n19/validity/` | 测量可重复前提 | 窗口级（描述）+ 条件级汇总 |
| ③ | 可区分性·特征消融+LOSO | `focus30_feature_ablation.py` | `focus30_n19/ablation/` | 主张1 主证据 + 特征归因 | 混合（窗级分类、被试级 LOSO 折） |
| ④ | 特征紧致性 | `focus30_compactness.py` | `focus30_n19/compactness/` | 主张2 主证据 | 窗口级 |
| ⑤★ | MMD 指标对比 | `focus30_mmd.py` | `focus30_n19/mmd/` | 分布层证据 + 阴性对照 | 混合（窗级度量、被试级检验） |
| ⑥ | 置换检验（方向修正） | `focus30_permutation.py` | `focus30_n19/permutation/` | 排除时间伪迹 | 混合（被试内置换 → 被试级推断） |
| ⑦ | 边界发现·逐样本失效 | `focus30_boundary.py` | `focus30_n19/boundary/` | 诚实边界声明 | **被试级** |
| ⑧ | 头动/眨眼伪迹控制 | `focus30_artifact_control.py` | `focus30_n19/artifact_control/` | 排除伪迹解释 | **被试级** |
| ⑨ | 非注视阴性对照（单独运行） | `focus30_nongaze_control.py` | `focus30_n19/nongaze/` | 通道特异性 | 混合（窗级特征、条件/被试级检验） |
| ⑩ | 身份混淆统计（单独运行） | `focus30_identity_stats.py` | `focus30_n19/identity/` | 指纹≠身份 | **被试级** |
| ⑪ | 时间进程 | `focus30_timecourse.py` | `focus30_n19/timecourse/` | 排除累积解释 | 混合（窗级斜率、被试级检验） |
| ⑫ | 眼动动态 | `focus30_gaze_dynamics.py` | `focus30_n19/dynamics/` | 增量特征 | 混合（窗级特征+LOSO、被试级 dz） |
| ⑬ | 跨数据集 GAIPAT | `focus30_cross_dataset.py` | `focus30_n19/cross_dataset/` | 外部效度 | 混合（同 ③） |
| ⑭★ | 联合分离性（置信椭圆） | `focus30_separability.py` | `focus30_n19/separability/` | 主张1 可视化 + 通道特异性 | **被试级为主** + 窗口级附录 |

> 运行顺序：⓪ → ① → （operator build）→ ③④⑥② → ⑦⑬ → ⑤⑭ → ⑧⑪⑫（⑨⑩ 单独运行）；一键跑除 ⑨⑩ 外全部：`focus30_operator_run_all.sh`（见 §6）。

### 5.2 逐实验说明（意义 / 流程 / 判读 / 输出文件逐一对应）

#### ⓪ 上游抽取 ｜ `extract_gamma_params.py` → `outputs/core_experiment/extraction/`
- **单元**：窗口级（产物为逐窗表，供所有下游使用）。
- **意义**：非实验，公共前置。把原始 JSONL 变成全管线共用的两张中间产物，保证所有实验用**同一窗口网格、同一偏差信号定义**。
- **流程**：遍历 `{subj}_{task}_{state}.jsonl` → `compute_gbf_features` 取逐帧偏差（`deviation_px_after_calibrate`，缺失回退"校准注视点-最近目标距离"）→ 滑窗 Gamma MLE（k̂/θ̂）+ σ/IQR + KS 拟合优度 → 逐窗参数表；逐段偏差原样存入 npz（供算子频域特征与拼表）；(被试×状态) 聚合拟合 → 聚合表；面部逐窗 PCA → 阴性对照特征；`extraction_summary.json` 记录质量计数。
- **输出**（`outputs/core_experiment/extraction/`）：
  - `gamma_params_table.csv` — 逐窗 Gamma 参数表（下游 ⑩⑪ 与算子构建的输入）；
  - `gamma_params_aggregated.csv` — (被试×状态) 聚合 Gamma 拟合表；
  - `frame_deviations.npz` — 每段逐帧偏差序列（算子频域特征/D_alert 的原始窗口来源）；
  - `facial_pca_window_features.csv` — 面部逐窗 PCA 特征（⑨/补充材料用）；
  - `extraction_summary.json` — 抽取质量计数（段数/窗数/无效帧）。
- **注意**：窗口网格来自本脚本 CLI 默认值（256/128），**不读** `focus_operator.yaml`（见 YAML 头部注释）。

#### ① 状态操纵检验（主分析门槛）｜ `focus30_state_manipulation.py` → `focus30_n19/state_manipulation/`
- **单元**：**被试级**（逐被试配对判定；n=19/20）。
- **意义**：证明"低专注"确实被诱导出来——用**独立于视频注视通道**的客观眼动指标（PERCLOS/眨眼率/长闭眼/虹膜遮蔽）做配对检验。这是 n=19 主分析合法性的前提；未通过者剔除。
- **流程**：读眼动仪导出 `eye_metrics_by_condition.csv`（每 被试×难度×状态 一行）→ 逐被试逐指标配对比较（低 vs 高）→ 通过/未通过判定 → 通过率 ≥80% 判 MAIN_ANALYSIS → 产出纳入名单。
- **判读**：all/easy/hard 条件 95–100% 通过 → 门槛通过（13 号未过 → 附录单列）。
- **输出**（`state_manipulation/`）：
  - `per_subject_pass.csv` — 每被试各指标通过情况（⑦ 边界发现也读它）；
  - `manipulation_stats.csv` — 各客观指标×条件的组级统计；
  - `included_subjects.csv` — **n=19 主分析名单**（operator build 的 `--include-csv`）；
  - `manipulation_summary.json` — 门槛决策与配置快照。

#### ② 视频眼动估计效度 ｜ `focus30_validity.py` → `focus30_n19/validity/`
- **单元**：窗口级度量 + 条件级汇总（描述性，无跨被试推断）。
- **意义**：证明"视频估计注视"这条**测量链**本身可重复（有效帧占比、分半信度），是所有下游特征的测量学前提。
- **流程**：直接读 FatigueGuard JSONL → 每条件统计有效帧占比（confidence≥0.5 且注视/偏差有限）→ 对 σ/IQR/LF 按时间分半做分半信度 → 汇总。
- **判读**：σ/IQR/LF 分半信度 ≥0.90 → 测量可重复。
- **输出**（`validity/`）：`validity_by_condition.csv`（各条件有效帧占比/置信度统计）、`split_half_reliability.csv`（σ/IQR/LF 分半信度）、`validity_summary.json`。

#### ③ 可区分性·特征消融 + LOSO ｜ `focus30_feature_ablation.py` → `focus30_n19/ablation/`
- **单元**：**混合**——窗级训练/预测，LOSO 折与泛化主张在被试级。
- **意义**：核心主张"可区分性"的**主证据**，同时回答"哪些特征组真正携带跨对象信息"（特征归因）。
- **流程**：读 `operator_features_n19.csv` → 对 8 个特征组（time / total_power / freq_abs / norm_spectral / d_alert_abs / d_alert_norm / d_alert / all）**+ 6 个单特征归因基线**（sigma / iqr / theta / k / LF_frac / MF_frac 各自单独）× 3 模式（all/easy/hard）分别训练**窗级线性 SVM**（C=1）→ **LOSO 19 折**（z-score 用训练折统计量，无泄漏）→ 汇总准确率 + 每折/每被试准确率（acc_high/acc_low）。
- **判读**：time 83.7%、all 85.7% → 可区分成立；norm_spectral 56.8%、d_alert_norm 57.8% ≈ 随机 → 两组无独立跨对象信息（与 ⑤⑥ 互证）；单特征基线（描述性、未校正）直接检验"σ/IQR 为主、θ 支持、k 辅助"是否在单特征层面成立（σ 与 IQR 同为尺度统计量、预期接近；k/LF_frac/MF_frac 预期≈随机）。
- **输出**（`ablation/`）：
  - `feature_ablation_loso.csv` — 各特征组×模式的 LOSO 准确率；
  - `per_subject_loso.csv` — 每被试逐折表现（**⑦ 边界发现的输入**）；
  - `feature_ablation_summary.json` — 基线（time-only）与各组增量。

#### ④ 特征紧致性 ｜ `focus30_compactness.py` → `focus30_n19/compactness/`
- **单元**：**窗口级**（Fisher/轮廓/LOSO 落簇/vs 随机均在窗口上；vs 随机的标签打乱也在窗级）。
- **意义**：核心主张"紧致性"的**主证据**：同一状态不同对象的窗特征聚成紧簇、两态分离、且显著优于随机标签。
- **流程**：读 operator 表 → 逐特征组 z-score → Fisher 比（类间距²/类内均方散布）、轮廓系数（按状态标签，采样 5000）、**LOSO 质心落簇**（留一被试建两态质心，held-out 被试每窗归最近质心：准确率 + margin）、vs 随机置换（打乱标签重算 Fisher，单尾 p）；另含**逐特征 1-D 紧致性基线**（sigma/iqr/theta/k/LF_frac/MF_frac 各自单独：1-D Fisher/轮廓/落簇——哪个特征自身最紧致）。
- **判读**：Fisher/轮廓显著优于随机（p=0.001）、LOSO 落簇 >70% → 紧致成立；freq_frac 组最弱 → 与 ③ 互证；单特征基线定位"哪个单特征承载紧致性"（与 ③ 的单特征 LOSO 对照阅读）。
- **输出**（`compactness/`）：`compactness_metrics.csv`（各特征组×模式全部紧致性指标）、`compactness_loso_per_subject.csv`（每被试落簇准确率）、`compactness_summary.json`。

#### ⑤★ MMD 指标对比 ｜ `focus30_mmd.py` → `focus30_n19/mmd/`
- **单元**：**混合**——MMD 度量在窗口分布上，推断（Wilcoxon/t）在被试级（19 对）。
- **意义**：**分布层面**的度量（与 ③④ 的几何度量互补）：横向对比"GBF 特征 vs 其源信号（偏差距离）vs 面部阴性对照"——证明 GBF 特征比源信号更紧致可分、面部对照不可分。
- **流程**：算子表表征（gbf_core=[σ,IQR] / gbf_time=[σ,IQR,θ,k] / **单特征基线 sigma / iqr / theta / k** / d_alert_abs / d_alert_norm / norm_spectral / all=13 维拼接）逐列 z-score → 每 (数据集×模式×表征) 一个 median-heuristic 带宽 → 每被试每状态：intra=MMD(该被试窗，同态其他被试窗 LOO)、inter=MMD(该被试窗，对状态 pooled)、sep=inter÷intra → 每状态配对 Wilcoxon + t；`--data-root/--gaipat-root` 追加**原始 JSONL 表征**（deviation=逐窗偏差距离 [mean,std]，即 GBF 源信号；facial=面部 140 维阴性对照）；GAIPAT 读其算子表。
- **判读**：gbf_core sep≈3.1(FG)/3.5(GAIPAT)、inter>intra 95–97%、p<1e-4 → 分布置上成立；面部 sep≈1（不可分）；谱形/d_alert_norm 最低且 FG 不显著。
- **输出**（`mmd/`）：
  - `mmd_per_subject.csv` — 每被试×状态×表征的 intra/inter/sep；
  - `mmd_summary.csv` — 各 (dataset, mode, representation, state) 汇总（**每表征两行：high_focus / low_focus**，日志只打印 low_focus 行）；
  - `mmd_summary.json` — 配置与 headline（all 模式 low_focus）；
  - `mmd_separability_bars.{png,pdf}` — 各表征 sep 对比条形图。
- **注意**：deviation/facial 两组行**需要传 `--data-root/--gaipat-root`**，缺省时 CSV 中不存在。

#### ⑥ 置换检验（方向修正）｜ `focus30_permutation.py` → `focus30_n19/permutation/`
- **单元**：**混合 → 被试级**——被试内窗标签置换产生每被试 Δ；组级检验在被试级聚合。
- **意义**：排除"时间顺序/任务结构"替代解释：若把条件标签打乱后效应消失，则效应真实。
- **流程**：读 operator 表 → 每被试每统计量 Δ=mean(低专注窗)−mean(高专注窗) → **被试内**打乱条件标签（保持各条件窗口数）重算 Δ ×10000 → 单尾上侧 p；组级 Δ=各被试 Δ 的均值 + 各被试同步置换。
- **判读**：σ/IQR/abs_TOTAL/d_alert_abs 组级 p=1e-4 且 **19/19 同向** → 效应真实非时间伪迹；d_alert_norm NS（与 ③⑤ 一致）。
- **输出**（`permutation/`）：`permutation_correct_direction.csv`（逐被试 + GROUP 行）、`permutation_summary.json`。

#### ⑦ 边界发现·逐样本失效 ｜ `focus30_boundary.py` → `focus30_n19/boundary/`
- **单元**：**被试级**（逐被试画像与失效案例）。
- **意义**：算子在**哪些人/哪些条件**失效——诚实、可解释的边界声明（论文 Boundary 段直接取材）。
- **流程**：读 **n20** 算子表（含 13 号）+ `ablation/per_subject_loso.csv`（每被试 LOSO 表现）+ `state_manipulation/per_subject_pass.csv` → 逐被试画像与失效旗标（θ 方向反转 / LOSO 错分 / 操纵未过）→ 失效案例表 + 失效模式聚类 → 自动生成边界陈述文档。
- **判读**：仅 04（θ 反向）+13（操纵）失效；σ 零反向、LOSO 零错分；失效集中于"弱失稳+高基线波动"簇 → 边界窄且可解释。
- **输出**（`boundary/`）：`per_subject_profile.csv`、`failure_cases.csv`、`failure_mode_clustering.csv`、`boundary_statement.md`（可直接入论文附录）、`boundary_summary.json`。

#### ⑧ 头动/眨眼伪迹控制 ｜ `focus30_artifact_control.py` → `focus30_n19/artifact_control/`
- **单元**：**被试级**（逐被试 Δ 相关与分半）。
- **意义**：排除"σ 抬升是眨眼/头动伪迹"的替代解释。
- **流程**：读眼动 CSV + n20 算子表 → 每被试 Δσ vs Δ眨眼率相关；按眨眼变化分半比较 Δσ 方向一致性。
- **判读**：Δσ 与 Δ眨眼率≈无关；低眨眼半组 10/10 Δσ>0 → 非眨眼伪迹。
- **输出**（`artifact_control/`）：`artifact_control.csv`（逐被试）、`artifact_summary.json`。

#### ⑨ 非注视阴性对照（单独运行）｜ `focus30_nongaze_control.py` → `focus30_n19/nongaze/`
- **单元**：混合——窗级特征，检验在条件/被试级。
- **意义**：通道特异性——**只用面部外观**（facial_landmark_35，不含任何注视/头姿字段）应无法区分状态；它与 ⑤⑭ 的面部面板互为补充（此实验做完整统计，⑤⑭ 是并排可视化）。
- **流程**：读原始 JSONL → 逐窗面部特征 [mean,std] → 条件间 Δ + 窗级 LOSO + 多重比较校正。
- **判读**：hard≈随机、easy 弱趋势 → 注视通道特异性成立。
- **输出**（`nongaze/`）：`nongaze_window_features.csv`、`nongaze_delta.csv`、`nongaze_loso.csv`、`nongaze_mc_correction.csv`、`nongaze_summary.json`。

#### ⑩ 身份混淆统计（单独运行）｜ `focus30_identity_stats.py` → `focus30_n19/identity/`
- **单元**：**被试级**（混合模型的随机效应即被试）。
- **意义**：量化"指纹≠身份"——状态效应是否被被试身份混淆（如实报告，不声称高度解耦）。
- **流程**：读 `extraction/gamma_params_table.csv` → 时域逐被试配对统计 + 线性混合模型（statsmodels 缺失时回退被试内估计量）→ 可选读 `frequency/band_tests.csv` 做多重比较校正、可选读 legacy `dann_results.csv` 报 ID-Acc 基线（缺失即跳过）。
- **输出**（`identity/`）：`time_domain_paired.csv`、`mixed_models.csv`、`id_acc_intake.csv`（可选）、`multiple_comparisons.csv`（可选）、`identity_summary.json`。

#### ⑪ 时间进程 ｜ `focus30_timecourse.py` → `focus30_n19/timecourse/`
- **单元**：**混合**——窗级拟合时间斜率，组检验在被试级（n=19 个斜率）。
- **意义**：排除"纯累积/习惯化"解释——σ 抬升不是随时间线性累积，而是持续性状态差异。
- **流程**：读 `extraction/` 的逐段偏差 → 段内时间分桶 → 每被试 σ 时间斜率 → 组级检验 + 中位轨迹图。
- **判读**：σ 时间斜率 NS（非纯累积）+ cv_within 下降 → 持续性抬升。
- **输出**（`timecourse/`）：`timecourse_slopes.csv`（逐被试斜率）、`timecourse_summary.json`、`figures/fig_timecourse_trajectory.{pdf,png}`（中位轨迹图）。

#### ⑫ 眼动动态 ｜ `focus30_gaze_dynamics.py` → `focus30_n19/dynamics/`
- **单元**：**混合**——窗级特征与 LOSO，效应量 dz 在被试级。
- **意义**：动态特征（眼速/注视时长/切换率）的组间差异与对 LOSO 的独立增量（P1 增量实验）。
- **流程**：读原始 JSONL 重建注视点 → 逐帧速度 → 逐窗动态特征 → 与 operator 表合并 → 组间比较 + "time vs time+dynamics" LOSO 增量。
- **判读**：眼速 209→653 px/s（dz=2.85，↑19/19）、LOSO +8.4pp → 增量成立；注视时长/切换率待调阈值重测。
- **输出**（`dynamics/`）：`gaze_dynamics_features.csv`、`gaze_dynamics_tests.csv`、`gaze_dynamics_increment.json`。

#### ⑬ 跨数据集 GAIPAT ｜ `focus30_cross_dataset.py` → `focus30_n19/cross_dataset/`
- **单元**：**混合**（同 ③：窗级分类、被试级 LOSO 折）。
- **意义**：外部效度——**同一算子/同一超参**换数据集（人群/任务/构念/单位全变）是否仍成立；不成立也不否定算子，只收窄边界。
- **流程**：读 GAIPAT JSONL（`{subj}_{task}_{step}_{event}_{block}_{label}.jsonl`；label 1=专注→alert、0=分心→fatigue、2/3 丢弃）→ 逐试次 `deviation_cm` → 半窗 W=128/S=64 → 与 FatigueGuard 完全相同的特征定义（YAML bands/spec_band）→ LOSO + 紧致性，并镜像 ③ 的**单特征归因基线**（sigma/iqr/theta/k/LF_frac/MF_frac 各自单独——哪个单特征负责跨数据集迁移）→ 边界文档。
- **判读**：时域 LOSO 84.3%（半窗）→ 94.7%（全窗）→ 跨数据集泛化成立；单特征行与 time 组对照阅读可定位迁移载体（描述性、未做多重比较校正）。
- **输出**（`cross_dataset/`）：`gaipat_operator_features.csv`（⑤ 也读它）、`gaipat_loso.csv`、`gaipat_compactness.csv`、`cross_dataset_boundary.md`、`cross_dataset_summary.json`。

#### ⑭★ 联合分离性（置信椭圆）｜ `focus30_separability.py` → `focus30_n19/separability/`
- **单元**：**被试级为主**（点/椭圆/置换均在被试均值上）+ 窗口级附录（`unit=window`）。
- **意义**：被试级指纹可分性的**直接可视化** + 通道特异性（并排面部阴性对照）。20261012 改版：主证据在被试级（与"跨对象"主张的量词一致，置换严格）。
- **流程**：读 operator 表 → 特征轴取代码顶部全局变量 `GBF_FEATURES`（默认 `[sigma, iqr]`，同族经验统计量，不与 θ/k 混轴；不走命令行）→ 每被试-状态一个**均值点**（19/态，每被试等权）→ 95% 置信椭圆 / SR=D_between/mean(R) / 椭圆重叠（蒙特卡洛）/ **状态标签置换 p（置换对象为被试点）** → 可选 `--data-root` 加面部 pc1/pc2 对照面板 → `--modes`（默认 all/easy/hard）**每模式一张图**。
- **判读**：被试级 SR=3.70(all)/3.04(easy)/4.32(hard)、overlap 15.8–27.5%、perm p=0.001 → 分离成立；**面部阴性对照实测** SR=0.16(all)/0.29(easy)/0.04(hard)、overlap 92–100%、perm p 全不显著 → 通道特异性成立。窗口级行（`unit=window`，SR≈1.39/重叠≈49%）仅作附录，**两单元数值不可比**（聚合缩小态内半径）。
- **输出**（`separability/`）：
  - `separability_metrics.csv` — 每通道×模式×**unit**（subject 主证据 / window 附录）的全部指标；
  - `separability_summary.json` — 配置 + per_mode + 通道特异性（subject 级）；
  - `separability_ellipses_{all,easy,hard}.{png,pdf}` — 每模式一张双面板图（图面只画被试级均值点+椭圆，版式对齐旧 fig3：注释框左上、High/Low focus 图例右下、椭圆无图例项）。

#### 说明：旧版椭圆（已归档，未改动）
plan-v3 Gamma θ/k 联合椭圆：原 `verify_h1_h2_core.py` → `figures.py::fig3_confidence_ellipses` 用 Gamma θ/k 画椭圆（被试均值点版式，即 ⑭ 现行图面风格的出处），随频域材料留在 `supplementary/`、内容零改动；主线已由 ⑭ 取代。θ/k 与 σ/IQR 方法不同源，故不混轴（见 §4）。

---

## 6. 运行方式

> **数据位置**：真实数据在远程 Linux 服务器；本地无真数据时可用 `mock/` 生成模拟数据做冒烟测试。

**前置**（服务器上，一次性）：
```bash
pip install -r requirements.txt
# ⓪ 上游抽取：JSONL → gamma_params_table.csv + frame_deviations.npz（窗口网格 256/128 为本脚本 CLI 默认值）
python scripts/extract_gamma_params.py --data-root <JSONL_ROOT> \
    --output-dir outputs/core_experiment/extraction --seed 42
```

**一键运行整条 GBF 管线**（①门槛 → 算子表 → ③④ → ⑥② → ⑦⑬ → ⑤⑭ → ⑫⑪⑧；不含 ⑨⑩）：
```bash
bash scripts/focus30_operator_run_all.sh <JSONL_DATA_ROOT> <EYE_METRICS_CSV> <GAIPAT_ROOT> [OUT]
# 环境变量：RUN_EXTRACT=true 先跑⓪抽取；SKIP_CROSS=true 跳过⑬；EXTRACT=... 抽取产物目录
```

**单独运行某个实验**（示例；⑨⑩ 只能单独运行）：
```bash
python scripts/focus30_operator_build.py --results-dir outputs/core_experiment/extraction \
    --include-csv outputs/focus30_n19/state_manipulation/included_subjects.csv \
    --output-dir outputs/focus30_n19/operator
python scripts/focus30_mmd.py --data-root <FG_JSONL> --gaipat-root <GAIPAT_JSONL>
#   算子特征表征默认读 operator_features_n19.csv + gaipat_operator_features.csv；
#   --data-root/--gaipat-root 追加"偏差距离 + 面部阴性对照"表征（缺省则只跑算子表征）
python scripts/focus30_separability.py --data-root <FG_JSONL>
#   椭圆特征轴在脚本顶部全局变量 GBF_FEATURES 指定（默认 [sigma, iqr]，不走命令行）；
#   --data-root 提供面部阴性对照面板（缺省则只画 GBF 面板）；
#   --modes 默认 all/easy/hard，每模式一张图 separability_ellipses_{mode}.{png,pdf}；
#   主证据（SR/椭圆/置换）在被试级均值点上计算；窗口级仅附录度量（unit=window），不画图
python scripts/focus30_compactness.py
python scripts/focus30_nongaze_control.py --data-root <FG_JSONL> --output-dir outputs/focus30_n19/nongaze
python scripts/focus30_identity_stats.py --results-dir outputs/core_experiment/extraction \
    --output-dir outputs/focus30_n19/identity
```

**本地测试**（无需真数据）：
```bash
python mock/make_mock_fatigueguard.py --output-dir /tmp/mock_fg --n-subjects 6   # schema 一致的模拟 JSONL
python -m pytest tests/ -q                # 活动单元测试（含 test_focus_mmd / test_focus_separability）
```

---

## 7. 输出目录完整对照（与 §5 编号一一对应）

### ⓪ `outputs/core_experiment/extraction/`（公共前置，所有实验的源头）
| 文件 | 内容 | 下游消费者 |
|---|---|---|
| `gamma_params_table.csv` | 逐窗 Gamma 参数（k̂/θ̂/σ/IQR/KS） | operator build、⑩⑪ |
| `gamma_params_aggregated.csv` | (被试×状态) 聚合 Gamma 拟合 | 补充材料 |
| `frame_deviations.npz` | 每段逐帧偏差序列 | operator build（频域/D_alert）、⑪ |
| `facial_pca_window_features.csv` | 面部逐窗 PCA 特征 | ⑨/补充材料 |
| `extraction_summary.json` | 抽取质量计数 | 人工核查 |

### `outputs/focus30_n19/`（主分析产物；`focus30_operator_run_all.sh` 产出除 ⑨⑩ 外全部）
| 子目录 | 实验 | 文件 | 内容 |
|---|---|---|---|
| `state_manipulation/` | ① | `per_subject_pass.csv` | 每被试各客观指标通过情况（⑦ 读） |
| | | `manipulation_stats.csv` | 指标×条件组级统计 |
| | | `included_subjects.csv` | **n=19 主分析名单**（operator build 读） |
| | | `manipulation_summary.json` | 门槛决策 |
| `operator/` | 算子表 | `operator_features_n19.csv` | **主分析特征表（③④⑤⑥⑦⑭ 的输入）** |
| | | `operator_features_n20.csv` | 全样本敏感性表（⑦⑧ 用） |
| | | `operator_build_summary.json` | 构建配置与快检 |
| `validity/` | ② | `validity_by_condition.csv` | 有效帧占比/置信度（各条件） |
| | | `split_half_reliability.csv` | σ/IQR/LF 分半信度 |
| | | `validity_summary.json` | 汇总 |
| `ablation/` | ③ | `feature_ablation_loso.csv` | 各特征组 LOSO 准确率 |
| | | `per_subject_loso.csv` | 每被试逐折表现（⑦ 读） |
| | | `feature_ablation_summary.json` | time-only 基线与增量 |
| `compactness/` | ④ | `compactness_metrics.csv` | Fisher/轮廓/LOSO落簇/vs随机 |
| | | `compactness_loso_per_subject.csv` | 每被试落簇准确率 |
| | | `compactness_summary.json` | 汇总 |
| `mmd/` | ⑤★ | `mmd_per_subject.csv` | 每被试×状态×表征 intra/inter/sep |
| | | `mmd_summary.csv` | 各组合汇总（每表征 high/low_focus 两行） |
| | | `mmd_summary.json` | 配置 + headline（low_focus） |
| | | `mmd_separability_bars.{png,pdf}` | 表征 sep 对比条形图 |
| `separability/` | ⑭★ | `separability_metrics.csv` | 指标（`unit` 列：subject 主/window 附录） |
| | | `separability_summary.json` | 配置 + per_mode + 通道特异性 |
| | | `separability_ellipses_{all,easy,hard}.{png,pdf}` | 每模式双面板椭圆图 |
| `permutation/` | ⑥ | `permutation_correct_direction.csv` | 逐被试 + 组级置换结果 |
| | | `permutation_summary.json` | 汇总 |
| `boundary/` | ⑦ | `per_subject_profile.csv` | 逐被试画像 |
| | | `failure_cases.csv` | 失效案例 |
| | | `failure_mode_clustering.csv` | 失效模式聚类 |
| | | `boundary_statement.md` | 边界陈述（论文附录取材） |
| | | `boundary_summary.json` | 汇总 |
| `cross_dataset/` | ⑬ | `gaipat_operator_features.csv` | GAIPAT 算子特征表（⑤ 读） |
| | | `gaipat_loso.csv` / `gaipat_compactness.csv` | LOSO / 紧致性 |
| | | `cross_dataset_boundary.md` | 跨数据集边界陈述 |
| | | `cross_dataset_summary.json` | 汇总 |
| `dynamics/` | ⑫ | `gaze_dynamics_features.csv` | 逐窗动态特征 |
| | | `gaze_dynamics_tests.csv` | 组间检验 |
| | | `gaze_dynamics_increment.json` | LOSO 增量 |
| `timecourse/` | ⑪ | `timecourse_slopes.csv` | 逐被试 σ 时间斜率 |
| | | `timecourse_summary.json` | 汇总 |
| | | `figures/fig_timecourse_trajectory.{pdf,png}` | 中位轨迹图 |
| `artifact_control/` | ⑧ | `artifact_control.csv` | 逐被试 Δσ vs Δ眨眼 |
| | | `artifact_summary.json` | 汇总 |
| `identity/` | ⑩（单独运行） | `time_domain_paired.csv`、`mixed_models.csv`、`id_acc_intake.csv`*、`multiple_comparisons.csv`*、`identity_summary.json` | 身份混淆统计（* 可选输入存在时才生成） |
| `nongaze/` | ⑨（单独运行） | `nongaze_window_features.csv`、`nongaze_delta.csv`、`nongaze_loso.csv`、`nongaze_mc_correction.csv`、`nongaze_summary.json` | 非注视阴性对照全套 |

> 补充材料的输出目录（`frequency/`、`self_anchor/` 等）见 §8，不属主线证据链。

---

## 8. 补充材料 / 被证伪的频域机制（`supplementary/`）

导师 20261001 评估明确：原 H2″"频域重分配"（LF↓、MF↑、总功率不放大）**已被数据推翻**——低专注时**全频段同放大 ~3.1×**（整体退化），绝对 PSD∝方差；"归一化占比 LF↓"是恒等式陷阱。物理意义改写为：**低专注时注视偏差整体幅度放大、分布变宽、尾部变厚**，而非频域重分配。

保留为**证伪/补充材料**（可运行，同级目录，导入路径不变）：
- `focus30_frequency.py`（→ `outputs/<base>/frequency/`）、`focus30_self_anchor.py`（→ `self_anchor/`）：Welch 分段频域 + S4.12 自我锚定（结论：LF 无法解释被试间稳定性差异，Branch B）；一键运行 `supplementary/focus30_run_all.sh`。
- `fft_fingerprint_analysis.py`：旧 FFT d_min 频域重分配分析。
- `verify_h1_h2_core.py`：plan-v3 H1/H2 Δ框架 + 联合分离性椭圆图（`figures.py::fig3`，ADF θ/k vs 面部阴性对照；⑭ 现行图面风格的出处）。
- `extract_gamma_params_txt.py`：`all_errors.txt` 格式的 Gamma 抽取（备用数据格式）。

支撑这些脚本的 `src/analysis/{figures,delta_framework,txt_adapter}.py` 保留在 `src/analysis/`（plan-v3 作图 / Δ框架），**不进主线**；`stats_tests.py` 含通用置信椭圆 / SR / Hotelling 数学，被**活动**的 `focus_separability.py` 复用，属共享库。

---

## 9. 归档：深度学习 track（`legacy/`）

早期 ADFNet / Mamba / DANN / GRL / 对比学习方案（`models/`、`training/`、`utils/`、`data/{dataset,split,gaipat_dataset}`、30 个脚本、5 个测试、`configs/default.yaml`）已整体归档，**冻结、不接入 `src/` 导入路径**。详见 `legacy/README.md`。与主线唯一的数据级联系：`train_dann_decoupling.py` 产出的 `dann_results.csv` 可被 `focus30_identity_stats.py` 可选读取（仅报告 ID-Acc 基线）。3 个旧 MMD 脚本已由此处的 `scripts/focus30_mmd.py` 合并取代。

---

## 10. 可复现性（`docs/reproducibility_checklist.md`）

投稿前**必须补齐、不得虚构**：IRB 编号、数据公开仓库 URL、分析代码 URL、摄像头型号、真实文献条目。当前为占位待补状态。

**统计口径**：主分析统一 **n=19**（13 号状态操纵未过 → 附录单列），全样本 n=20 作敏感性另报；正文不得混用 20/20 与 19/19。

---

## 11. 依赖

- **活动 GBF 管线**：`numpy / scipy / scikit-learn / pandas / matplotlib / pyyaml / tqdm / pytest`，`statsmodels` 可选（缺失时混合模型回退到被试内估计量）。见 `requirements.txt`。
- **legacy 深度 track**：额外需 `torch`、`mamba-ssm`（已在 `requirements.txt` 中注释，不影响主线安装）。

---

## 12. 一句话总结

GBF 是一个从注视轨迹提取窗口级 σ/IQR/θ 特征的**跨对象专注算子**：在 FatigueGuard（n=19）上**可区分**（LOSO 84–86%；被试级椭圆 SR 3.0–4.3、置换 p=0.001）、**紧致**（Fisher/轮廓/MMD separability 显著优于随机）、**稳定**（置换 19/19、跨难度/K/窗长一致）、**边界很窄**（仅 04/13 失效），并在 GAIPAT（62 人，跨人群/任务/单位）**泛化成立**（时域 LOSO 94.7%）；核心特征为时域 σ/IQR/θ（+ 眼动速度增量），频域谱形与 d_alert_norm 无独立跨对象信息（原频域重分配假说已证伪）。
