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
├── scripts/                     # ★ 活动 GBF 管线（19 个 focus30_*.py + 上游抽取 + 运行器）
│   ├── extract_gamma_params.py         # 上游：JSONL → gamma_params_table.csv + frame_deviations.npz
│   ├── focus30_state_manipulation.py   # 门槛：状态操纵检验 → included_subjects.csv (n=19)
│   ├── focus30_operator_build.py       # 构建算子特征表 → operator_features_n19/n20.csv
│   ├── focus30_compactness.py          # 紧致性 (T2)
│   ├── focus30_feature_ablation.py     # 可区分性·特征消融 + LOSO (T3；被试级宏平均/中位/AUC 为主、池化窗级为辅)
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
│   ├── focus30_eval_metrics.py         # ★ 评估严谨性 (D6-7；GAIPAT 协议核对+混淆矩阵+被试级宏平均/macro CI+cluster bootstrap CI+窗长/非重叠窗敏感性+合格线)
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
├── legacy/                             # ▣ 归档的深度学习 track（冻结，不接入导入；见 §9）
├── requirements.txt                    # 活动依赖（legacy 的 torch/mamba 已注释）
└── README_GBF.md                       # 本文件

```

图例：★=算子核心　◇=补充/证伪　▣=归档冻结

---

## 4. 算子定义（GBF v1.0，已冻结）

机读定义见 `configs/focus_operator.yaml`，正式规范见 `docs/focus_operator_spec.md`，代码真源 `src/analysis/focus_operator.py`。**v1.0 冻结契约**（导师 20261016「三冻结」）：`OPERATOR_CORE=(sigma,iqr)`、`OPERATOR_SUPPORT=(theta,)`、`OPERATOR_AUX=(k,)`、`OPERATOR_OUTPUT=[σ,IQR,θ](+k)`、`OPERATOR_EXCLUDED=[LF_frac,MF_frac,d_alert_norm,abs_*]`；确定性入口 `extract_operator(deviation, valid, fs, window, stride)` → `[n_windows, 3]`（无 RNG、不读标签、只做特征，单元测试保证同输入同输出）；时域核心由原子估计器 `window_time_features()` 单一来源产出，`drift_window_features`/`build_operator_features`/窗网格重建全部共用它（重构后数值逐位一致）。

- **输入**：逐帧注视点、目标位置、有效帧标记（30 Hz 视频估计，`confidence ≥ 0.5` 且坐标有限）。
- **窗口**：FatigueGuard 主分析 size=256、stride=128（与 Gamma 表同网格）；**GAIPAT 主网格 256/128（与主分析同窗；短试次下每段约 1 窗、共 721 窗）**，128/64 作短试次敏感性。
- **输出**：窗口级特征向量 x_W=[σ,IQR,θ]（+k 辅助）/ 连续专注稳定性分数（非硬分类；评估器 `s_W=wᵀz(x_W)+b` 非算子本体）。
- **特征组**（算子输出 vs 消融候选）：
  - `time`（**= v1.0 算子输出**）：`sigma`(σ)、`iqr` 核心，`theta`(θ) 支持，`k` 辅助 —— σ/IQR 为主、θ 支持、k 辅助；
  - `freq_abs`（**消融候选，排除出算子**）：`abs_ULF/LF/MF/TOTAL/NOISE`（单窗周期图频带绝对功率；≈整体幅度代理）；
  - `freq_frac`（**消融候选，排除**）：`LF_frac`、`MF_frac`（归一化谱形，LOSO≈随机）；
  - `d_alert`（**消融候选**）：`d_alert_abs`（辅助标量，等价整体幅度）、`d_alert_norm`（排除，≈随机）；
  - `dynamics`（**不进核心算子**，v1.0 定稿）：`eye_vel_med`、`fixation_dur_med`、`switch_rate`。实测眼速 dz=2.85、对 LOSO 增量 +8.4pp（⑫），但依赖逐帧速度阈值解析、阈值的敏感性尚未闭合，故**只作为"算子外增量证据"在补充材料报告**，不写入算子定义、不进 ③④⑤⑥⑭ 的特征表。
- **跨对象机制**：LOSO（留一被试），测试被试仅用自身几何校准，**不用**专注标签/基线/再训练；z-score/SVM 权重/质心只在训练折估计。
- **核心特征锁定**：σ、IQR（主）+ θ（支持）+ k（辅助）。
- **明确排除**：归一化谱形（`LF_frac/MF_frac`）、`d_alert_norm`、频域占比（LOSO≈随机，无独立跨对象信息）。单特征消融（③④⑬，覆盖全部 13 个可用特征）与后向删除（`all_minus_<组>`）给出逐项证据：去掉时域整组 LOSO −6.7pp，去掉频域/D_alert 整组 ≤0.3pp。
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
   (④)          (③)          (⑥)          (⑤)           (⑭)            (⑦)◀─ablation(_n20)+state_manipulation
   ▲             ▲                                         ▲
   │             │                                         │
 GAIPAT JSONL ──focus30_cross_dataset.py(⑬，主 256/128 + 敏感性 128/64)
 FatigueGuard JSONL（可选，追加 deviation/facial 表征）──────┘（mmd/separability 亦可选读原始 JSONL）

 FatigueGuard JSONL ──focus30_validity.py(②，--signals-dir 时附逐帧 confidence 核查)、
                      focus30_nongaze_control.py(⑨)、focus30_gaze_dynamics.py(⑫)
 extraction/ ────────focus30_timecourse.py(⑪)
 eye_metrics CSV + operator_n20 ──focus30_artifact_control.py(⑧)
 extraction/ (+frequency 可选 +dann 可选) ──focus30_identity_stats.py(⑩)
 signals/*.npz + frame_deviations.npz ──focus30_closure_sensitivity.py(⑮ 逐窗无闭眼)、
                                        focus30_validframe_check.py(⑯ 有效帧核查)
 operator_n19 + gaipat_*_features.csv + frame_deviations.npz
                    ──focus30_eval_metrics.py(⑰ 协议核对+被试级宏平均/macro CI+混淆矩阵+cluster CI+窗长/非重叠敏感性+合格线)
 各产物 CSV ─────────focus30_main_figures.py(4 张主图 → figures/)

 n=20 全样本敏感性：③④⑥ 各以 operator_features_n20.csv 重跑 → ablation_n20/ compactness_n20/ permutation_n20/
 （13 号跨对象 LOSO 由 ablation_n20/per_subject_loso.csv 第 20 折给出，经 ⑦ --per-subject-loso-n20 回填附录）
```

### 5.1 实验 ↔ 脚本 ↔ 输出目录 对照总表

| 编号 | 实验 | 脚本（scripts/） | 输出目录（outputs/） | 证据链角色 | 分析单元 |
|---|---|---|---|---|---|
| ⓪ | 上游抽取（非实验，公共前置） | `extract_gamma_params.py` | `core_experiment/extraction/` | 全管线统一输入 | 窗口级（产物单元） |
| ① | 状态操纵检验（门槛） | `focus30_state_manipulation.py` | `focus30_n19/state_manipulation/` | 数据可信前提 → n=19 | **被试级** |
| ② | 视频眼动估计效度 | `focus30_validity.py` | `focus30_n19/validity/` | 测量可重复前提 | 窗口级（描述）+ 条件级汇总 |
| ③ | 可区分性·特征消融+LOSO | `focus30_feature_ablation.py` | `focus30_n19/ablation/` | 主张1 主证据 + 特征归因 | **被试级宏平均为主**（窗级分类、池化窗级为辅） |
| ④ | 特征紧致性 | `focus30_compactness.py` | `focus30_n19/compactness/` | 主张2 主证据 | 窗口级 |
| ⑤★ | MMD 指标对比 | `focus30_mmd.py` | `focus30_n19/mmd/` | 分布层证据 + 阴性对照 | 混合（窗级度量、被试级检验） |
| ⑥ | 置换检验（方向修正） | `focus30_permutation.py` | `focus30_n19/permutation/` | 排除时间伪迹 | 混合（被试内置换 → 被试级推断） |
| ⑦ | 边界发现·逐样本失效 | `focus30_boundary.py` | `focus30_n19/boundary/` | 诚实边界声明（13 号 LOSO 由 n20 第 20 折回填） | **被试级** |
| ⑧ | 头动/眨眼伪迹控制 | `focus30_artifact_control.py` | `focus30_n19/artifact_control/` | 排除伪迹解释 | **被试级** |
| ⑨ | 非注视阴性对照 | `focus30_nongaze_control.py` | `focus30_n19/nongaze/` | 通道特异性 | 混合（窗级特征、条件/被试级检验） |
| ⑩ | 身份混淆统计 | `focus30_identity_stats.py` | `focus30_n19/identity/` | 指纹≠身份 | **被试级** |
| ⑪ | 时间进程 | `focus30_timecourse.py` | `focus30_n19/timecourse/` | 排除累积解释 | 混合（窗级斜率、被试级检验） |
| ⑫ | 眼动动态 | `focus30_gaze_dynamics.py` | `focus30_n19/dynamics/` | 增量特征 | 混合（窗级特征+LOSO、被试级 dz） |
| ⑬ | 跨数据集 GAIPAT | `focus30_cross_dataset.py` | `focus30_n19/cross_dataset{,_w256,_w256_nonoverlap,_w128_nonoverlap}/` | 外部效度（主 256/128 池化 94.7%，128/64 敏感性，256/256、128/128 非重叠敏感性；合格线按被试级宏平均≥85%） | **被试级宏平均为主**（同 ③） |
| ⑭★ | 联合分离性（置信椭圆） | `focus30_separability.py` | `focus30_n19/separability/` | 主张1 可视化 + 通道特异性 | **被试级为主** + 窗口级附录 |
| ⑮★ | 逐窗无闭眼敏感性 (D4) | `focus30_closure_sensitivity.py` | `focus30_n19/closure_sensitivity/` | 闭眼污染控制（openframe 主变体） | **被试级**（窗级特征→被试级 Δ + 置换） |
| ⑯★ | 有效帧核查 (D4) | `focus30_validframe_check.py`（+`focus30_validity.py --signals-dir`） | `focus30_n19/validframe_check/`、`validity/validframe_closed_eye_check.csv` | "valid=100% 为何/闭眼帧是否有效"核查 | 帧级（描述） |
| ⑰★ | 评估严谨性 (D6-7) | `focus30_eval_metrics.py` | `focus30_n19/eval_metrics/` | GAIPAT 协议核对 + 混淆矩阵 + 被试级宏平均/macro CI + cluster bootstrap CI + 窗长/非重叠窗敏感性 + 合格线判定 | **被试级宏平均为主**（池化窗级为辅，两种被试级 bootstrap CI） |
| — | 4 张主图定稿 (D10) | `focus30_main_figures.py` | `focus30_n19/figures/` | 消融条形/置换分布/跨数据集对比（紧致椭圆复用 ⑭） | — |

> **LOSO 主准确率统计单元（导师 20261120）：被试级宏平均为主、池化窗级为辅。**每被试 LOSO 准确率等权平均（宏平均）/中位数 + 宏平均 AUC（SVM 决策分数）回答"新被试的平均表现"；池化窗级准确率受窗重叠影响、窗数多的被试权重偏大，仅作辅助口径（历史数值 83.7%/94.7% 均为池化口径，保留对照）。主统计量配 macro bootstrap 95% CI（均匀重采样被试准确率），池化口径配被试级 cluster bootstrap CI（重采样被试后池化其窗）。非重叠窗（stride=window）作敏感性对照。**合格线按被试级宏平均判定**：GAIPAT time ≥85%；FG time 较池化 83.7% 下降 ≤5pp（下限 78.7%）。**20261120 服务器实测：FG time 宏平均 83.7%（中位 85.6%、AUC 0.937、macro CI [80.1,87.4]，较池化下降 0.0pp）达标；GAIPAT 256/128 time 宏平均 92.6%（中位 95.6%、AUC 0.991、macro CI [88.6,95.8]）达标**（③⑬⑰ 产物含 `subj_macro_acc/subj_median_acc/subj_macro_auc/macro_ci_*` 列）。
> 运行顺序：⓪ → ① → （operator build）→ ③④⑥② → ③④⑥(n20) → ⑦⑬(两网格+两非重叠网格) → ⑰ → ⑤⑭ → ⑨⑩ → ⑧⑪⑫ → ⑮⑯ → 主图；`focus30_operator_run_all.sh` 一键跑全部（失败只告警不中断）（见 §6）。
> **样本口径**：除 ①（门槛，n=20 决策）、⑦（边界，含 13 号做附录画像）与 ⑧ 的全样本敏感性外，所有分析一律 `--include-subjects included_subjects.csv` 过 n=19 门槛——**包括读原始 JSONL 的通道**（⑤ 的 deviation/facial 表征、⑭ 的面板、⑨、⑩），否则会出现 19 人的 GBF 面板旁边摆 20 人的阴性对照。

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
- **流程**：直接读 FatigueGuard JSONL → 每条件统计有效帧占比（confidence≥0.5 且注视/偏差有限）→ 对 σ/IQR/LF 按时间分半做分半信度 → 汇总。**传 `--signals-dir` 时追加 D4 有效帧核查**：把 `signals/*.npz` 逐帧 EAR→occlusion（`occ=clip(1−ear/ear_ref,0,1)`，`ear_ref=mean(iris_d_ref/eye_w_ref)`，闭眼=occ≥0.5，与上游 perclos_50 corr=0.978）按 ±1 帧偏移对齐到 JSONL 帧，输出 `validframe_closed_eye_check.csv`（闭眼/睁眼分组：valid 比例、confidence 中位/IQR/min、conf≥0.5 比例、坐标有限比例 + missing_confidence 诊断）。
- **判读**：有效帧占比 19/19 = 1.00；分半信度**实测**（Pearson r）σ/IQR/LF = 0.889/0.861/0.894（all）、0.927/0.886/0.914（easy）、0.895/0.860/0.812（hard），Spearman-Brown 折算整长度为 0.94/0.93/0.94、0.96/0.94/0.95、0.94/0.92/0.90 → 测量可重复；**不要**写成"三指标全部 ≥0.90"，半卷 Pearson 里 IQR 与 hard 的 LF 未达 0.90。RMSE 为**校准后偏差的 RMS 代理**（中位 367.7 px，范围 192.7–889.7），不是眼动仪式留出校准 RMSE，`calib_rmse_is_proxy=true`；换算成视角需要屏幕几何参数（§10 待填）。
- **D4 核查结论（服务器实测，n=19，690,153 帧、闭眼 26.6%）**：闭眼帧 **valid=1 比例=1.0000、confidence 中位 0.9996（IQR 0.0006、min 0.9909）、conf≥0.5 比例=1.0、缺失 confidence 比例=0.0**，坐标有限比例=1.0 → **闭眼帧确实被算作有效**；valid_ratio=1.000 的根因是**估计器在闭眼时并不降低置信度、仍输出有限注视点**（并非"缺失 confidence 被当作通过"——该 NaN-pass 规则在本数据不触发）。有效性门对闭眼无拦截力 → 闭眼污染必须靠 ⑮ 逐窗无闭眼敏感性处理。闭眼帧偏差中位 467 px vs 睁眼 265 px（池化中位差约 202 px）。
- **输出**（`validity/`）：`validity_by_condition.csv`（各条件有效帧占比/置信度统计）、`split_half_reliability.csv`（σ/IQR/LF 分半信度）、`validframe_closed_eye_check.csv`（D4 闭眼核查，需 `--signals-dir`）、`validity_summary.json`（含 `closed_eye_validity` 块）。

#### ③ 可区分性·特征消融 + LOSO ｜ `focus30_feature_ablation.py` → `focus30_n19/ablation/`
- **单元**：**被试级宏平均为主**（每被试 LOSO 准确率等权）+ 池化窗级为辅；窗级训练/预测，LOSO 折与泛化主张在被试级（导师 20261120 口径）。
- **意义**：核心主张"可区分性"的**主证据**，同时回答"哪些特征组真正携带跨对象信息"（特征归因）。
- **流程**：读 `operator_features_n19.csv` → 对 8 个特征组（time / total_power / freq_abs / norm_spectral / d_alert_abs / d_alert_norm / d_alert / all）× 3 模式（all/easy/hard）训练**窗级线性 SVM**（C=1）→ **LOSO 19 折**（z-score 用训练折统计量，无泄漏）→ 汇总**被试级宏平均/中位准确率 + 宏平均 AUC（decision_function 分数，单类别被试不计入 AUC）+ 池化窗级准确率/AUC（辅）** + 每折/每被试准确率（acc_high/acc_low）与 AUC。消融网格由 `focus_operator.ablation_subsets()` 自动补全：**表内每个可用特征单列**（13 个）+ **后向删除** `all_minus_<组>`，共 23 个 subset × 3 模式 = 69 行，与 ④⑬ 同口径。
- **判读**（all 模式；**主口径=被试级宏平均，20261120 实测**：time 83.7%（中位 85.6%、AUC 0.937、macro CI [80.1,87.4]）、all 85.7%（中位 88.1%、AUC 0.947）；合格线 time 宏平均 ≥78.7% → 较池化下降 0.0pp，达标。以下单特征/后向数值两口径几乎重合）：time 83.7%、all 85.7% → 可区分成立；norm_spectral 56.8%、d_alert_norm 57.8% ≈ 随机 → 两组无独立跨对象信息（与 ⑤⑥ 互证）。**单特征归因**（描述性、未校正）：σ 78.2% / IQR 69.0% / θ 63.1% / **k 53.1%≈随机** → "σ 主、IQR 次、θ 支持、k 仅辅助"在单特征层面成立；谱形 LF_frac 56.9% / MF_frac 56.7% ≈ 随机。**频带单特征**：abs_MF 77.2%、abs_TOTAL 75.0%、abs_NOISE 75.0%、abs_LF 67.6%、abs_ULF 59.4%——绝对功率≈整体幅度的代理（与已证伪的"频域重分配"一致，不构成频段特异信息）。**后向删除**：去掉 time 整组 LOSO −6.7pp（83.7→79.0 与全特征 85.7 比），去掉 freq_abs +0.1pp、freq_frac −0.3pp、d_alert −0.3pp → 三类辅助组去掉都不掉分。
- **输出**（`ablation/`）：
  - `feature_ablation_loso.csv` — 各特征组×模式的 LOSO 结果：`subj_macro_acc/subj_median_acc/subj_macro_auc/n_auc_subjects`（主）+ `accuracy/pooled_auc`（辅）+ `fold_acc_mean/fold_acc_std`（兼容旧列名，fold_acc_mean≡subj_macro_acc）；
  - `per_subject_loso.csv` — 每被试逐折表现（accuracy/acc_high/acc_low/**auc**；**⑦ 边界发现的输入**）；
  - `feature_ablation_summary.json` — 基线（time-only）与各组增量 + `statistical_unit` 口径声明 + `subject_level_primary`（time/all 的被试级主统计量）。

#### ④ 特征紧致性 ｜ `focus30_compactness.py` → `focus30_n19/compactness/`
- **单元**：**窗口级**（Fisher/轮廓/LOSO 落簇/vs 随机均在窗口上；vs 随机的标签打乱也在窗级）。
- **意义**：核心主张"紧致性"的**主证据**：同一状态不同对象的窗特征聚成紧簇、两态分离、且显著优于随机标签。
- **流程**：读 operator 表 → 逐特征组 z-score → Fisher 比（类间距²/类内均方散布）、轮廓系数（按状态标签，采样 5000）、**LOSO 质心落簇**（留一被试建两态质心，held-out 被试每窗归最近质心：准确率 + margin）、**两种置换**：① 窗口级打乱标签（`fisher_p_vs_random`，描述性——窗内嵌套在被试里，属伪重复）；② **被试级整对标签互换**（`fisher_p_subject_swap`，配对设计的符号翻转，置换单元=被试，**这才是推断用的 p**）。消融网格与 ③ 同样自动补全：13 个单特征各算 1-D Fisher/轮廓/落簇 + 4 个 `all_minus_<组>`，共 22 subset × 3 模式。
- **判读**：被试级置换 p ≤0.003（除 **k：p=0.076 不显著**、θ/LF_frac/MF_frac/freq_frac p≈0.002–0.003）、LOSO 落簇 all 76.5% / time 73.3% / sigma 76.9% → 紧致成立；freq_frac 落簇 57.2% 最弱 → 与 ③ 互证。**注意读法**：Fisher 的置换 p 只说明"状态标签确实携带几何信息"，近随机子集（LF_frac/d_alert_norm）也能拿到显著 p 而落簇只有 57%——**跨对象结论以落簇率与 ③ 的 LOSO 准确率为准，p 不作独立主张**。单特征紧致性排序 σ(2.12) > abs_MF(1.09) > abs_TOTAL(1.02) > d_alert_abs(0.98) > IQR(0.92) > … > k(0.047)，与 ③ 的单特征 LOSO 排序一致。
- **输出**（`compactness/`）：`compactness_metrics.csv`（各特征组×模式全部紧致性指标）、`compactness_loso_per_subject.csv`（每被试落簇准确率）、`compactness_summary.json`。

#### ⑤★ MMD 指标对比 ｜ `focus30_mmd.py` → `focus30_n19/mmd/`
- **单元**：**混合**——MMD 度量在窗口分布上，推断（Wilcoxon/t）在被试级（19 对）。
- **意义**：**分布层面**的度量（与 ③④ 的几何度量互补）：横向对比"GBF 特征 vs 其源信号（偏差距离）vs 面部阴性对照"——证明 GBF 特征比源信号更紧致可分、面部对照不可分。
- **流程**：算子表表征（gbf_core=[σ,IQR] / gbf_time=[σ,IQR,θ,k] / **单特征基线 sigma / iqr / theta / k** / d_alert_abs / d_alert_norm / norm_spectral / all=13 维拼接）逐列 z-score → 每 (数据集×模式×表征) 一个 median-heuristic 带宽 → 每被试每状态：intra=MMD(该被试窗，同态其他被试窗 LOO)、inter=MMD(该被试窗，对状态 pooled)、sep=inter÷intra → 每状态配对 Wilcoxon + t；`--data-root/--gaipat-root` 追加**原始 JSONL 表征**（deviation=逐窗偏差距离 [mean,std]，即 GBF 源信号；facial=面部 140 维阴性对照）；GAIPAT 读其算子表。
- **判读**：gbf_core sep≈3.1(FG)/3.5(GAIPAT)、inter>intra 95–97%、p<1e-4 → 分布置上成立；面部 sep≈1（不可分）；谱形/d_alert_norm 最低且 FG 不显著。**deviation/facial 两表征已过 `--include-subjects` n=19 门槛并在服务器重跑落库**（facial sep 0.972、p=0.0955 NS；deviation intra 0.337 → gbf_core 0.226）。
- **输出**（`mmd/`）：
  - `mmd_per_subject.csv` — 每被试×状态×表征的 intra/inter/sep；
  - `mmd_summary.csv` — 各 (dataset, mode, representation, state) 汇总（**每表征两行：high_focus / low_focus**，日志只打印 low_focus 行）；
  - `mmd_summary.json` — 配置与 headline（all 模式 low_focus）；
  - `mmd_separability_bars.{png,pdf}` — 各表征 sep 对比条形图。
- **注意**：deviation/facial 两组行**需要传 `--data-root/--gaipat-root`**，缺省时 CSV 中不存在；这两条原始 JSONL 通道同样过 `--include-subjects`（n=19），否则会出现 19 人 GBF 面板旁摆 20 人阴性对照（13 号只在门槛/边界里作为 n=20 设计出现）。

#### ⑥ 置换检验（方向修正）｜ `focus30_permutation.py` → `focus30_n19/permutation/`
- **单元**：**混合 → 被试级**——被试内窗标签置换产生每被试 Δ；组级检验在被试级聚合。
- **意义**：排除"时间顺序/任务结构"替代解释：若把条件标签打乱后效应消失，则效应真实。
- **流程**：读 operator 表 → 每被试每统计量 Δ=mean(低专注窗)−mean(高专注窗) → **被试内**打乱条件标签（保持各条件窗口数）重算 Δ ×10000 → 单尾上侧 p；组级 Δ=各被试 Δ 的均值 + 各被试同步置换。
- **判读**：σ/IQR/abs_TOTAL/d_alert_abs 组级 p=1e-4 且 **19/19 同向** → 效应真实非时间伪迹；d_alert_norm NS（与 ③⑤ 一致）。
- **输出**（`permutation/`）：`permutation_correct_direction.csv`（逐被试 + GROUP 行）、`permutation_summary.json`。

#### ⑦ 边界发现·逐样本失效 ｜ `focus30_boundary.py` → `focus30_n19/boundary/`
- **单元**：**被试级**（逐被试画像与失效案例）。
- **意义**：算子在**哪些人/哪些条件**失效——诚实、可解释的边界声明（论文 Boundary 段直接取材）。
- **流程**：读 **n20** 算子表（含 13 号）+ `ablation/per_subject_loso.csv`（n=19 主口径每被试 LOSO）+ **`--per-subject-loso-n20 ablation_n20/per_subject_loso.csv`**（n=20 敏感性 20 折，用于回填 13 号）+ `state_manipulation/per_subject_pass.csv` → 逐被试画像与失效旗标（θ 方向反转 / LOSO 错分 / 操纵未过）→ 失效案例表 + 失效模式聚类 → 自动生成边界陈述文档；`loso_source` 列区分 n19/n20 来源。
- **判读**：仅 04（θ 反向）+13（操纵）失效；σ 零反向、LOSO 零错分；**13 号跨对象 LOSO 不再是 NaN——由 n=20 第 20 折补算 = 91.4%**（acc_high 97.8%/acc_low 84.9%，`loso_source=n20`）→ 13 号能被其余 19 人模型正确分类，"排除仅因门槛、非算子失效"有直接数据支撑；失效集中于"弱失稳+高基线波动"簇 → 边界窄且可解释。
- **输出**（`boundary/`）：`per_subject_profile.csv`、`failure_cases.csv`、`failure_mode_clustering.csv`、`boundary_statement.md`（可直接入论文附录）、`boundary_summary.json`。

#### ⑧ 头动/眨眼伪迹控制 ｜ `focus30_artifact_control.py` → `focus30_n19/artifact_control/`
- **单元**：**被试级**（逐被试 Δ 相关与分半）。
- **意义**：排除"σ 抬升是眨眼/头动伪迹"的替代解释。
- **流程**：读眼动 CSV + 算子表（**默认 n19 + `--include-subjects`**；不传门槛文件即为 n=20 全样本敏感性）→ 每被试 Δσ vs Δ眨眼率相关；按**每个**伪迹指标的变化量中位数分半，各自的低变化半组做符号检验（blink / perclos / closure 三行都进 `artifact_summary.json`，不再是手工补算）。
- **判读**（n=19 重算）：Δσ 中位 +75.9 px、19/19 为正；Δσ vs Δ眨眼 ρ=−0.12 (p=0.62) 无关，vs ΔPERCLOS ρ=+0.47 (p=0.044)、vs Δ长闭眼 ρ=+0.65 (p=0.0026) 显著共变（如实报告：长闭眼本身是低专注的行为表现，与 σ 同源）；三个低伪迹变化半组均 **10/10 Δσ>0**（中位 +78.2/+69.1/+69.1 px，p=9.8e-04）→ 控制后效应仍在，**非眨眼伪迹**。
- **输出**（`artifact_control/`）：`artifact_control.csv`（逐被试）、`artifact_summary.json`。

#### ⑨ 非注视阴性对照 ｜ `focus30_nongaze_control.py` → `focus30_n19/nongaze/`（已落库，n=19）
- **单元**：混合——窗级特征，检验在条件/被试级。
- **意义**：通道特异性——**只用面部外观**（facial_landmark_35，不含任何注视/头姿字段）应无法区分状态；它与 ⑤⑭ 的面部面板互为补充（此实验做完整统计，⑤⑭ 是并排可视化）。
- **流程**：读原始 JSONL（**过 `--include-subjects` n=19 门槛**）→ 逐窗面部特征 [mean,std] → 条件间 Δ + 窗级 LOSO + 多重比较校正。
- **判读**：面部外观跨对象 LOSO all 52.6% / easy 57.9% / hard 52.7%（随机 50%），逐指标 Δ 经 Bonferroni/FDR 校正后全不显著（easy pc1 原始 p=0.029 → 校正后 0.058 NS，只写"未过校正的弱趋势"）→ 注视通道特异性成立。与 ⑭ 面板、⑤ facial 三处独立测量互证。
- **输出**（`nongaze/`）：`nongaze_window_features.csv`、`nongaze_delta.csv`、`nongaze_loso.csv`、`nongaze_mc_correction.csv`、`nongaze_summary.json`。

#### ⑩ 身份混淆统计 ｜ `focus30_identity_stats.py` → `focus30_n19/identity/`（已落库，n=19）
- **单元**：**被试级**（混合模型的随机效应即被试）。
- **意义**：量化"指纹≠身份"——状态效应是否被被试身份混淆（如实报告，不声称高度解耦）。
- **流程**：读 `extraction/gamma_params_table.csv`（过 `--include-subjects` → n=19）→ 时域逐被试配对统计 + 线性混合模型（statsmodels 缺失时回退被试内估计量）→ 可选读 `frequency/band_tests.csv` 做多重比较校正、可选读 legacy `dann_results.csv` 报 ID-Acc 基线（缺失即跳过）。n=19 门槛下实测：σ paired p=3.8e-06、dz=3.01、19/19 同向；IQR p=3.8e-06、dz=2.06；θ p=3.8e-05、dz=1.33、18/19（θ 的例外即 ⑦ 的 04 号，两处已对上）。混合模型在本机 statsmodels 缺失时回退被试内固定效应（窗级自由度，伪重复）→ 附录以**配对检验 + 同向计数**为准，混合模型点估计仅作参照。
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
- **判读**：眼速 209→653 px/s（dz=2.85，↑19/19）、LOSO +8.4pp → 增量成立；注视时长/切换率待调阈值重测。**定稿：`dynamics` 不并入算子 v1.0**（依赖逐帧速度阈值解析），本实验改作"算子外增量证据"进补充材料；核心算子保持无阈值的时域分布统计量（见 §4）。
- **输出**（`dynamics/`）：`gaze_dynamics_features.csv`、`gaze_dynamics_tests.csv`、`gaze_dynamics_increment.json`。

#### ⑬ 跨数据集 GAIPAT ｜ `focus30_cross_dataset.py` → `focus30_n19/cross_dataset{,_w256,_w256_nonoverlap,_w128_nonoverlap}/`
- **单元**：**被试级宏平均为主**（同 ③：窗级分类、被试级 LOSO 折、池化窗级为辅）。
- **意义**：外部效度——**同一算子/同一超参**换数据集（人群/任务/构念/单位全变）是否仍成立；不成立也不否定算子，只收窄边界。
- **流程**：读 GAIPAT JSONL（`{subj}_{task}_{step}_{event}_{block}_{label}.jsonl`；label 1=专注→alert、0=分心→fatigue、2/3 丢弃）→ 逐试次 `deviation_cm` → **主网格 W=256/S=128（与 FatigueGuard 主分析同窗；短试次下每段约 1 窗、共 721 窗）→ `cross_dataset_w256/`；短试次敏感性 W=128/S=64（2156 窗）→ `cross_dataset/`；非重叠窗敏感性 W=256/S=256 与 W=128/S=128（stride=window，导师 20261120）→ `cross_dataset_w256_nonoverlap/`、`cross_dataset_w128_nonoverlap/`** → 与 FatigueGuard 完全相同的特征定义（YAML bands/spec_band）→ LOSO（**被试级宏平均/中位 + 宏平均 AUC 为主，池化窗级为辅**）+ 紧致性，消融网格用同一个 `ablation_subsets()` **补全到与 ③ 完全同口径**（全部可用特征的单特征 + `all_minus_<组>` 后向删除 + total_power/freq_abs/norm_spectral/d_alert 组行），紧致性同样带被试级标签互换 p → 边界文档（含合格线判定）。
- **判读**：**主网格 256/128 时域池化 LOSO 94.7%**（σ 94.9%、紧致 σ Fisher 8.36/落簇 92.7%）；128/64 短试次 84.3%（σ 81.2%、σ Fisher 2.38/落簇 79.7%）作敏感性 → 跨数据集泛化成立且**不依赖窗长**（详见 ⑰ 窗长/非重叠敏感性）。**以上为池化窗级口径（辅）；导师合格线（20261120）改按被试级宏平均判定：time 宏平均 ≥85% → 实测 92.6%（中位 95.6%、宏平均 AUC 0.991、macro CI [88.6,95.8]，下限亦 ≥85%）达标**（`cross_dataset_summary.json.pass_line` 与边界 md 自动判定；宏平均 AUC 按 46/62 名两类齐全被试计算）。k 两网格双双不稳（256/128 LOSO 66.4% 但 recall 30/97 偏向；128/64 落簇 46.2% 低于随机）→ "辅助/不稳定"有双重证据。**构念边界**：GAIPAT 是 focused/distracted（分心），≠疲劳性低专注；跨数据集成立≠分布外泛化。
- **输出**（四个网格目录同构）：`gaipat_operator_features.csv`（⑤⑰ 读）、`gaipat_loso.csv`（含 `subj_macro_acc/subj_median_acc/subj_macro_auc/pooled_auc` 主辅列）、`gaipat_per_subject_loso.csv`（每被试准确率/AUC/窗数）、`gaipat_compactness.csv`、`cross_dataset_boundary.md`（被试级宏平均为主报告 + 合格线）、`cross_dataset_summary.json`（含 `time_domain_subject_macro_accuracy` 与 `pass_line`）。

#### ⑭★ 联合分离性（置信椭圆）｜ `focus30_separability.py` → `focus30_n19/separability/`
- **单元**：**被试级为主**（点/椭圆/置换均在被试均值上）+ 窗口级附录（`unit=window`）。
- **意义**：被试级指纹可分性的**直接可视化** + 通道特异性（并排面部阴性对照）。20261012 改版：主证据在被试级（与"跨对象"主张的量词一致，置换严格）。
- **流程**：读 operator 表 → 特征轴取代码顶部全局变量 `GBF_FEATURES`（默认 `[sigma, iqr]`，同族经验统计量，不与 θ/k 混轴；不走命令行）→ 每被试-状态一个**均值点**（19/态，每被试等权）→ 95% 置信椭圆 / SR=D_between/mean(R) / 椭圆重叠（蒙特卡洛）/ **状态标签置换 p（置换对象为被试点）** → 可选 `--data-root` 加面部 pc1/pc2 对照面板 → `--modes`（默认 all/easy/hard）**每模式一张图**。
- **判读**：被试级 SR=3.70(all)/3.04(easy)/4.32(hard)、overlap 15.8–27.5%、perm p=0.001 → 分离成立；**面部阴性对照实测（已过 n=19 门槛）** SR=0.205(all)/0.317(easy)/0.100(hard)、overlap 91.7–100%、perm p 全不显著 → 通道特异性成立。窗口级行（`unit=window`，SR≈1.39/重叠≈49%）仅作附录，**两单元数值不可比**（聚合缩小态内半径）。
- **输出**（`separability/`）：
  - `separability_metrics.csv` — 每通道×模式×**unit**（subject 主证据 / window 附录）的全部指标；
  - `separability_summary.json` — 配置 + per_mode + 通道特异性（subject 级）；
  - `separability_ellipses_{all,easy,hard}.{png,pdf}` — 每模式一张双面板图（图面只画被试级均值点+椭圆，版式对齐旧 fig3：注释框左上、High/Low focus 图例右下、椭圆无图例项）。

#### ⑮★ 逐窗无闭眼敏感性 (D4) ｜ `focus30_closure_sensitivity.py` → `focus30_n19/closure_sensitivity/`
- **单元**：窗级特征 → **被试级** Δ + 组级置换（推断在被试）。
- **意义**：直接回答"σ/IQR 抬升会不会是闭眼帧混进窗统计造成的"。主分析**不**剔除闭眼帧（valid_ratio=1.000 时有效性门拦不住，见 ⑯）；本实验把 `signals/*.npz` 逐帧 EAR 对齐到逐帧偏差（±1 帧偏移由"闭眼帧使注视估计跳变"数据驱动选择，offset=0，两偏移均报告），按 occ≥0.5 判闭眼，用 `window_time_features(w, valid=open_mask)` 只在**睁眼帧**上重算算子核心。
- **流程**：逐窗输出 closure_frac + 全帧/睁眼帧 σ/IQR/θ/k → 四变体逐被试 Δσ（低−高）：`baseline_allframe`（全帧基线）、`openframe`（**主变体**：全部窗、仅睁眼帧入统计）、`lowclosure_lt5pct`（闭眼<5% 的窗）、`strict_noclosure`（完全无闭眼的窗）→ 符号检验 + 被试内窗标签置换。
- **判读**（n=19）：baseline +81.9 px（19/19，sign p=1.9e-06）；**openframe +59.1 px（中位）/ +73.7（均值）、17/17 同向、sign p=7.6e-06、置换 p=1e-4**；lowclosure +67.8（14/15）；strict +20.7（4/4，仅 6.7% 窗完全无闭眼、功效低，作方向佐证）。→ **剔除闭眼帧后 σ 抬升仍显著：效应不能由闭眼单独解释**；但闭眼+头动共同污染不能完全排除（见 ⑯/⑧ 与边界声明）。闭眼定义与上游 perclos_50 corr=0.978/mae=0.045（同一 occlusion）。
- **输出**（`closure_sensitivity/`）：`closure_window_features.csv`（逐窗）、`closure_sensitivity_per_subject.csv`（四变体逐被试 Δ）、`closure_summary.json`（组级 Δ/两种 p/offset/validation/closed−open 偏差差）。

#### ⑯★ 有效帧核查 (D4) ｜ `focus30_validframe_check.py` → `focus30_n19/validframe_check/`（+ `validity/validframe_closed_eye_check.csv`）
- **单元**：帧级（描述性）。
- **意义**：核查"为什么有效帧恒为 1.000？闭眼帧是否被算作有效？"——导师点名的必做项。
- **流程**：本地部分（`focus30_validframe_check.py`，读 frame_deviations.npz + signals，无需原始 JSONL）：闭眼/睁眼分组的**坐标有限比例**与偏差分布；服务器部分（`focus30_validity.py --signals-dir`）：加逐帧 **confidence 中位/IQR/min、conf≥0.5 比例、缺失 confidence 比例**与 valid 分组。
- **判读**（n=19，690,153 帧、闭眼 26.6%）：闭眼帧 dev_finite=**1.0000**、confidence 中位 **0.9996**、缺失 confidence 比例 **0.0** → **闭眼帧确被算作有效**；valid=1.000 的根因是估计器闭眼时仍报高置信度、输出有限点（**不是** NaN-pass 规则）；闭眼帧偏差中位 467 vs 睁眼 265 px（池化中位差约 202 px；⑮ 的 +71.3 px 是逐段平均口径，两者不混用）。
- **输出**：`validframe_check/validframe_closed_eye_check.csv` + `validframe_check_summary.json`；服务器版 `validity/validframe_closed_eye_check.csv`（含 confidence 列）与 `validity_summary.json.closed_eye_validity`。

#### ⑰★ 评估严谨性 (D6-7) ｜ `focus30_eval_metrics.py` → `focus30_n19/eval_metrics/`
- **单元**：**被试级宏平均为主**（macro bootstrap CI）、池化窗级为辅（cluster bootstrap CI）；窗级二项 CI 无效（伪重复）。
- **意义**：导师要求"GAIPAT 协议核对、混淆矩阵、置信区间、窗长敏感性"+ 20261120 追加"LOSO 主准确率统计单元说清楚：被试级宏平均为主、池化窗级为辅；主表加被试级宏平均/中位/AUC；非重叠窗敏感性；合格线按宏平均判定"。
- **流程**：① 协议核对——GAIPAT 标签映射（1→高/0→低/2,3 弃）、`deviation_cm`、fps 假设、各窗网格、状态仅 {alert,fatigue}、状态平衡 ±10%、构念=分心≠疲劳；② 主表——每 subset 的**被试级宏平均/中位准确率 + 宏平均 AUC + macro bootstrap 95% CI（主）**，池化混淆矩阵 2×2 + recall/precision/F1/平衡准确率 + 池化 accuracy/AUC + cluster bootstrap CI（辅）；③ 窗长/非重叠敏感性——FG 用 `extract_operator` 在 128/64、256/128、512/256（重叠）与 **128/128、256/256、512/512（非重叠，stride=window）**重建时域特征重跑 LOSO，GAIPAT 用四网格特征表（含 256/256、128/128），`overlap` 列标记；④ **合格线判定**——GAIPAT time 被试级宏平均 ≥85%；FG time 被试级宏平均较同 run 池化 time 下降 ≤5pp（池化参考 83.7% → 宏平均下限 78.7%），结论写入 summary/md。
- **判读**（**主口径=被试级宏平均，20261120 服务器实测**）：FG time 宏平均 83.7% macro CI[80.1,87.4]（中位 85.6%、AUC 0.937；池化 83.7%、recall 84/83 无类别偏向）、all 85.7% [82.5,88.8]（AUC 0.947）、σ 78.2% [74.4,82.1]（AUC 0.873）；**GAIPAT 256/128 time 宏平均 92.6% macro CI[88.6,95.8]（中位 95.6%、AUC 0.991；池化 94.7% CI[93.4,96.0] 为辅）——宏平均与 CI 下限均 ≥85% 合格线**。宏平均低于池化（92.6 vs 94.7）源于窗数不均衡加权，中位 95.6% 高于宏平均说明少数低准确率被试拉低均值。k 53.1% [49.7,57.1]（CI 含 50%、AUC 0.598）且混淆矩阵退化（recall 90/17；GAIPAT 128/64 recall 0/100、宏平均 AUC 0.384<0.5）→ k 无可用信息。窗长敏感性（time 宏平均）：FG 80.8/83.7/85.2%（三重叠网格），GAIPAT 83.5/92.6%；**非重叠对照：FG 128/128、256/256、512/512 = 81.0/84.3/84.7%（与重叠网格 CI 衔接）；GAIPAT 256/256 与 256/128 逐行一致（短试次每段约 1 窗、事实已非重叠）、128/128 = 78.8%** → 时域载体不依赖窗长与窗重叠。**合格线自动判定：FG time 下降 0.0pp ≤5pp PASS；GAIPAT time 92.6% ≥85% PASS。**
- **输出**：`eval_confusion_ci.csv`（主辅双口径全列）、`eval_window_sensitivity.csv`（含 `overlap` 标记与被试级列）、`eval_summary.json`（含 protocol_check、`statistical_unit`、`pass_lines`）、`eval_metrics_summary.md`（§2 主表被试级在前、§3 非重叠对照、§4 合格线判定）。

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

**一键运行整条 GBF 管线**（①门槛 → 算子表 → ③④ → n=20 敏感性[2b]/[3] → ⑥② → ⑦(含 13 号 LOSO 回填)+⑬(两网格+两非重叠网格) → ⑰评估严谨性(被试级宏平均为主+合格线) → ⑤⑭ → ⑨⑩ → ⑫⑪⑧ → ⑮闭眼敏感性+⑯有效帧核查；全部过 n=19 门槛）：
```bash
bash scripts/focus30_operator_run_all.sh /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/hongmo_eye_metrics/eye_metrics_by_condition.csv /root/autodl-tmp/shenxy/XDU/Dataset/gaipat/20260723_GAIPAT 
# 环境变量：RUN_EXTRACT=true 先跑⓪抽取；SKIP_CROSS=true 跳过⑬；EXTRACT=... 抽取产物目录
#           EYE_SIGNALS=... 逐帧眼开度 signals 目录（默认 outputs/hongmo_eye_metrics/signals，供 ⑮⑯② 与 ⑰ 协议核对）
```

**4 张主图定稿**（只读产物 CSV，本地可跑）：
```bash
python scripts/focus30_main_figures.py --base outputs/focus30_n19 --output-dir outputs/focus30_n19/figures
#   fig1 消融条形 / fig3 置换分布（忠实复现 perm_group 零分布）/ fig4 跨数据集对比；
#   fig2 紧致散点/椭圆 = ⑭ 的 separability_ellipses_*.png（复用，不重画）
```

**单独运行某个实验**（示例；⑨⑩ 已并入一键脚本，也可单独复跑）：
```bash
python scripts/focus30_operator_build.py --results-dir outputs/core_experiment/extraction \
    --include-csv outputs/focus30_n19/state_manipulation/included_subjects.csv \
    --output-dir outputs/focus30_n19/operator
python scripts/focus30_mmd.py --data-root /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate --gaipat-root <GAIPAT_JSONL> \
    --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv
#   算子特征表征默认读 operator_features_n19.csv + gaipat_operator_features.csv；
#   --data-root/--gaipat-root 追加"偏差距离 + 面部阴性对照"表征（缺省则只跑算子表征）；
#   --include-subjects 同时过滤这两条原始 JSONL 通道，保证与 GBF 面板同为 n=19
python scripts/focus30_separability.py --data-root /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate \
    --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv
#   椭圆特征轴在脚本顶部全局变量 GBF_FEATURES 指定（默认 [sigma, iqr]，不走命令行）；
#   --data-root 提供面部阴性对照面板（缺省则只画 GBF 面板）；
#   --modes 默认 all/easy/hard，每模式一张图 separability_ellipses_{mode}.{png,pdf}；
#   主证据（SR/椭圆/置换）在被试级均值点上计算；窗口级仅附录度量（unit=window），不画图
python scripts/focus30_compactness.py    # 含全特征单特征消融 + 被试级标签互换置换 p
python scripts/focus30_nongaze_control.py --data-root /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv --output-dir outputs/focus30_n19/nongaze
python scripts/focus30_identity_stats.py --results-dir outputs/core_experiment/extraction --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv --output-dir outputs/focus30_n19/identity
# ⑮ 逐窗无闭眼敏感性 / ⑯ 有效帧核查（本地即可跑，读产物 npz，不需原始 JSONL）：
python scripts/focus30_closure_sensitivity.py --signals-dir outputs/hongmo_eye_metrics/signals \
    --results-dir outputs/core_experiment/extraction --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv
python scripts/focus30_validframe_check.py --results-dir outputs/core_experiment/extraction \
    --signals-dir outputs/hongmo_eye_metrics/signals --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv
# ② 服务器版逐帧 confidence 核查（读 JSONL）：
python scripts/focus30_validity.py --data-root <JSONL_ROOT> --signals-dir outputs/hongmo_eye_metrics/signals \
    --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv --output-dir outputs/focus30_n19/validity
# ⑰ 评估严谨性（协议核对+被试级宏平均/macro CI+混淆矩阵+cluster CI+窗长/非重叠敏感性+合格线，读特征表，本地可跑）：
python scripts/focus30_eval_metrics.py --features outputs/focus30_n19/operator/operator_features_n19.csv \
    --include-subjects outputs/focus30_n19/state_manipulation/included_subjects.csv \
    --gaipat-grid "128_64=outputs/focus30_n19/cross_dataset/gaipat_operator_features.csv" \
    --gaipat-grid "256_128=outputs/focus30_n19/cross_dataset_w256/gaipat_operator_features.csv" \
    --gaipat-grid "256_256=outputs/focus30_n19/cross_dataset_w256_nonoverlap/gaipat_operator_features.csv" \
    --gaipat-grid "128_128=outputs/focus30_n19/cross_dataset_w128_nonoverlap/gaipat_operator_features.csv" \
    --results-dir outputs/core_experiment/extraction
#   FG 窗网格默认 128/64;256/128;512/256;128/128;256/256;512/512（后三个为非重叠对照，--window-grids 可改）
#   GAIPAT 非重叠特征表由 focus30_cross_dataset.py --window-size 256 --stride 256（及 128/128）生成
```

**本地测试**（无需真数据）：
```bash
python mock/make_mock_fatigueguard.py --output-dir /tmp/mock_fg --n-subjects 6   # schema 一致的模拟 JSONL
python -m pytest tests/ -q                # 活动单元测试 132 passed（含 test_focus_closure / test_focus_eval / test_loso_subject_level / extract_operator 冻结契约）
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

### `outputs/focus30_n19/`（主分析产物；`focus30_operator_run_all.sh` 产出全部 ⓪–⑰）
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
| | | `validframe_closed_eye_check.csv` | **D4 闭眼帧核查（需 `--signals-dir`）**：闭眼/睁眼分组 valid/confidence/finite |
| | | `validity_summary.json` | 汇总（含 `closed_eye_validity` 块） |
| `ablation/` | ③ | `feature_ablation_loso.csv` | 各特征组 LOSO：被试级宏平均/中位/AUC（主）+ 池化准确率/AUC（辅） |
| | | `per_subject_loso.csv` | 每被试逐折表现（accuracy/acc_high/acc_low/auc；⑦ 读） |
| | | `feature_ablation_summary.json` | time-only 基线与增量 + 统计单元口径 + 被试级主统计量 |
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
| `cross_dataset/` | ⑬ | `gaipat_operator_features.csv` | GAIPAT 算子特征表（⑤⑰ 读；**128/64 短试次敏感性网格**） |
| | | `gaipat_loso.csv` / `gaipat_compactness.csv` | LOSO（被试级宏平均/中位/AUC 主 + 池化辅）/ 紧致性（23 subset 全网格） |
| | | `gaipat_per_subject_loso.csv` | 每被试 LOSO 准确率/AUC/窗数 |
| | | `cross_dataset_boundary.md` | 跨数据集边界陈述（被试级宏平均为主 + ≥85% 合格线判定） |
| | | `cross_dataset_summary.json` | 汇总（含 `time_domain_subject_macro_accuracy`、`pass_line`） |
| `cross_dataset_w256/` | ⑬ | 同上 | **256/128 主网格**（721 窗；time 被试级宏平均 92.6% ≥85% 达标，池化 94.7% 为辅） |
| `cross_dataset_w256_nonoverlap/` | ⑬ | 同上 | **256/256 非重叠窗敏感性**（stride=window；导师 20261120） |
| `cross_dataset_w128_nonoverlap/` | ⑬ | 同上 | **128/128 非重叠窗敏感性**（stride=window；导师 20261120） |
| `ablation_n20/` `compactness_n20/` `permutation_n20/` | ③④⑥(n20) | 同名文件 | **n=20 全样本敏感性**（13 号 LOSO=91.4% 出自 `ablation_n20/per_subject_loso.csv` 第 20 折，⑦ 回填） |
| `closure_sensitivity/` | ⑮ | `closure_window_features.csv`、`closure_sensitivity_per_subject.csv`、`closure_summary.json` | 逐窗 closure_frac、睁眼帧 σ/IQR、四变体逐被试 Δσ + 组级检验 |
| `validframe_check/` | ⑯ | `validframe_closed_eye_check.csv`、`validframe_check_summary.json` | 闭眼/睁眼分组坐标有限比例与偏差分布（本地口径） |
| `eval_metrics/` | ⑰ | `eval_confusion_ci.csv`、`eval_window_sensitivity.csv`、`eval_summary.json`、`eval_metrics_summary.md` | GAIPAT 协议核对 + 被试级宏平均/中位/AUC + macro CI（主）+ 池化混淆矩阵 + cluster CI（辅）+ 窗长/非重叠窗敏感性（FG 六网格/GAIPAT 四网格，`overlap` 标记）+ 合格线判定（`pass_lines`） |
| `figures/` | 主图 | `fig1_ablation_bars.{png,pdf}`、`fig3_permutation_dist.{png,pdf}`、`fig4_cross_dataset.{png,pdf}` | 3 张生成主图（fig2=⑭ 椭圆复用；`focus30_main_figures.py`） |
| `dynamics/` | ⑫ | `gaze_dynamics_features.csv` | 逐窗动态特征 |
| | | `gaze_dynamics_tests.csv` | 组间检验 |
| | | `gaze_dynamics_increment.json` | LOSO 增量 |
| `timecourse/` | ⑪ | `timecourse_slopes.csv` | 逐被试 σ 时间斜率 |
| | | `timecourse_summary.json` | 汇总 |
| | | `figures/fig_timecourse_trajectory.{pdf,png}` | 中位轨迹图 |
| `artifact_control/` | ⑧ | `artifact_control.csv` | 逐被试 Δσ vs Δ眨眼 |
| | | `artifact_summary.json` | 汇总 |
| `identity/` | ⑩ | `time_domain_paired.csv`、`mixed_models.csv`、`id_acc_intake.csv`*、`multiple_comparisons.csv`*、`identity_summary.json` | 身份混淆统计（* 可选输入存在时才生成） |
| `nongaze/` | ⑨ | `nongaze_window_features.csv`、`nongaze_delta.csv`、`nongaze_loso.csv`、`nongaze_mc_correction.csv`、`nongaze_summary.json` | 非注视阴性对照全套 |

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

**状态（20261020）**：摄像头型号（笔记本前置 RGB，30 fps，1920×1080）、代码受控访问方式、GAIPAT 数据 URL、参考文献条目已填入交付文档；数据可用性声明模板已备（原始数据私有不可公开；提供去标识化派生数据/汇总统计/分析代码；受控访问需重新取得同意或伦理批准）。**仍待作者补齐、不得虚构**：IRB/伦理豁免判定编号、正式代码仓库 URL/DOI、屏幕几何参数（视角换算用）。逐帧 confidence 核查已在服务器完成（`validity/validframe_closed_eye_check.csv`）。

**统计口径**：主分析统一 **n=19**（排除状态操纵未过的 13 号；13 号只在附录单列，其跨对象 LOSO=91.4% 由 n=20 敏感性第 20 折补算、`loso_source=n20`），全样本 n=20 作敏感性另报（`ablation_n20/ compactness_n20/ permutation_n20/`）；正文不得混用 20/20 与 19/19。**过门槛的方式是统一传 `--include-subjects included_subjects.csv`**——读原始 JSONL 的通道（⑤ deviation/facial、⑭ 面部面板、⑨、⑩）也必须过，否则同一张图里 GBF 面板 19 人、阴性对照 20 人。**仍为 n=20 的只有两处设计使然**：① 状态操纵门槛（用全样本决定谁进主分析）、⑦ 边界画像（13 号必须出现在失效个案表里）。**GAIPAT 主网格冻结为 256/128**（池化 time 94.7%；**20261120 起合格线按被试级宏平均判定：time 宏平均 ≥85% → 实测 92.6% 达标**），128/64 为短试次敏感性、256/256 与 128/128 为非重叠窗敏感性（256/256 与主网格逐行一致；128/128 宏平均 78.8%）——正文引用 GAIPAT 数字时须带网格与统计单元（被试级宏平均/池化窗级）标注，不得混用各网格的数。**LOSO 主准确率统计单元：被试级宏平均为主、池化窗级为辅**（导师 20261120；见 §5.1 注），FG time 被试级宏平均合格线为较池化 83.7% 下降 ≤5pp（≥78.7%）→ 实测下降 0.0pp 达标。

---

## 11. 依赖

- **活动 GBF 管线**：`numpy / scipy / scikit-learn / pandas / matplotlib / pyyaml / tqdm / pytest`，`statsmodels` 可选（缺失时混合模型回退到被试内估计量）。见 `requirements.txt`。
- **legacy 深度 track**：额外需 `torch`、`mamba-ssm`（已在 `requirements.txt` 中注释，不影响主线安装）。

---

## 12. 一句话总结

GBF 是一个从注视轨迹提取窗口级 σ/IQR/θ 特征的**跨对象专注算子**（v1.0 已冻结：核心 σ/IQR、支持 θ、辅助 k，确定性入口 `extract_operator()`）：在 FatigueGuard（n=19）上**可区分**（LOSO 84–86%，被试级 bootstrap CI 全远离随机；被试级椭圆 SR 3.0–4.3、置换 p=0.001）、**紧致**（Fisher 在被试级标签互换下 p≤0.003，仅 k 例外 p=0.076；LOSO 落簇 73–77%；MMD separability 显著）、**稳定**（置换 19/19（n=20：20/20）、跨难度/K/窗长一致）、**边界很窄**（仅 04/13 失效，13 号 LOSO=91.4% 已补算）、**闭眼污染已核查并控制**（闭眼帧 100% 有限且 conf≈0.999 → 确被算作有效；剔除后 openframe Δσ+59.1 px、17/17、p=7.6e-6 → 非闭眼伪迹；头动未独立控制如实写为边界）；并在 GAIPAT（62 人，跨人群/任务/单位，主网格 256/128）**泛化成立**（时域 LOSO 94.7%，CI [93.4, 96.0] ≥85% 及格线；混淆矩阵无类别偏向）；核心特征为时域 σ/IQR（主）+ θ（支持）+ k（辅助，单特征近随机、CI 含 50%），频域谱形与 d_alert_norm 无独立跨对象信息（原频域重分配假说已证伪），眼动速度作为**算子外增量证据**报告（不并入算子定义）。结论限定"初步支持 L2 视频眼动估计版"。
