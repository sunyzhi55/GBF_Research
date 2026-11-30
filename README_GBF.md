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
| `focus30_*`（旧脚本文件名） | `gbf.py <command>` | P2 重构后旧文件名不再存在；命令表见 `python scripts/gbf.py --list`，旧名仍作别名可用 |
| alert / fatigue（内部状态码） | **high-focus / low-focus**（高/低专注） | `state` 列取值 `alert`=高专注、`fatigue`=低专注 |
| 疲劳状态 | 专注程度 | 不区分"不专注"与"疲劳"类型 |
| 免校准 | 免**个体专注**基线/标注/再训练 | **仍需**标准注视点几何校准 |

---

## 3. 仓库结构

```
GBF_Research/
├── scripts/
│   ├── gbf.py                     # ★ 唯一入口：python scripts/gbf.py <command>（--list 列全部命令；旧脚本名作别名仍可用）
│   ├── run_all.sh                 # 一键流水线（产物路径由 src/analysis/paths.py 提供，脚本内不写死路径）
│   └── README.md                  # 旧脚本名 → 新命令 对照表（迁移期参考）
├── src/
│   ├── analysis/
│   │   ├── focus_operator.py      # ★ 算子唯一真源：v1.0 冻结契约（CORE/SUPPORT/AUX/EXCLUDED）+ extract_operator() + window_time_features()
│   │   ├── paths.py               # ★ outputs/ 布局唯一真源：DIRS + GAIPAT_GRIDS（改布局只改这里）
│   │   ├── experiments/           # 23 个实验模块：一个实验一个文件，CLI 与原 focus30_*.py 完全一致
│   │   │   ├── extract.py  operator_build.py  gate.py  validity.py  validframe.py
│   │   │   ├── ablation.py  compactness.py  permutation.py  separability.py  mmd.py
│   │   │   ├── cross_dataset.py  eval_metrics.py  nongaze.py  channel_comparison.py
│   │   │   ├── closure.py  artifact_control.py  profile.py  timecourse.py  dynamics.py
│   │   │   ├── identity_stats.py  identity_probe.py  tf_asymmetry.py  main_figures.py
│   │   │   └── __init__.py        # 命令注册表 + 旧名别名 + 分发（惰性 import）
│   │   ├── focus_eval.py          # ★ 评估严谨性：被试级宏平均/AUC、macro & cluster bootstrap CI、含 loso_predictions / loso_fold_stats
│   │   ├── focus_closure.py       # ★ 闭眼纯函数：EAR→occlusion、±1 帧对齐、逐窗闭眼特征、有效帧核查（两口径）
│   │   ├── focus_compactness.py   # 紧致性：Fisher/轮廓/LOSO 落簇 + 被试级标签互换置换
│   │   ├── focus_mmd.py           # ★ MMD：intra/inter/separability（RBF，median 带宽）
│   │   ├── focus_separability.py  # ★ 联合分离性：复用 stats_tests 的椭圆/SR 数学
│   │   ├── channel_metrics.py     # ★ 三通道对比共享电池（GBF/facial/eye）
│   │   ├── focus_raw.py           # ★ 原始逐窗加载（偏差距离 + 面部阴性对照），MMD/分离性共用
│   │   ├── normalize.py           # 去重：z-score（ref=<训练折> 供 LOSO/k 折）
│   │   ├── subjects.py            # 去重：included_subjects.csv 解析（condition / accepted / strict）
│   │   ├── plotting.py            # 去重：95% 置信椭圆 + png/pdf 落盘
│   │   ├── focus_freq.py  focus_stats.py  gamma_window.py  nature_style.py
│   │   ├── fft_features.py  stats_tests.py
│   │   └── figures.py / delta_framework.py / txt_adapter.py   # 补充材料支撑库（见 §8）
│   └── data/
│       ├── io.py                  # discover_sequences / iter_jsonl / parse_points
│       └── features.py            # nearest_target_distance / compute_gbf_features（deviation_field 覆盖）
├── configs/focus_operator.yaml    # ★ 算子机读定义（仅 window/bands/spectral_vector_band/d_alert.k 被消费）
├── docs/                          # 规格书 / 预注册修订 / 可复现清单（已纳入版本管理）
│   ├── focus_operator_spec.md  preregistration_revision.md  reproducibility_checklist.md
├── tests/                         # 活动测试；test_refactor_contracts.py 锁定去重前后的等价性
├── tools/                         # 研发工具（stdlib 可实现，无 scipy 也能跑）
│   ├── verify_refactor.py         # 结构闸门：编译 / AST 等价 / CLI 契约 / 失效路径扫描
│   ├── regress.py                 # 数值回归：62 个 headline 数字 + 产物哈希
│   ├── migrate_outputs.py         # outputs/ 布局迁移（可逆，只删逐字节副本）
│   └── make_manifest.py           # 生成 outputs/MANIFEST.json
├── outputs/                       # 结果产物，按证据链分组（地图见 outputs/README.md；本体不进 git）
├── supplementary/                 # ◇ 被证伪的频域机制材料（保留，不进主线；见 §8）
├── mock/                          # 模拟数据生成器（无真数据时冒烟测试）
├── legacy/                        # ▣ 归档的深度学习 track（冻结，不接入导入；见 §9）
├── requirements.txt
└── README_GBF.md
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

> **数值结果统一见 [outputs/experiment_report.md](outputs/experiment_report.md)**（按证据链分类，含输出目录↔代码总表）；本节只保留方法、流程与判据。

### 5.0 数据流（谁读什么、产出什么）

```
FatigueGuard JSONL ──gbf.py extract(⓪)──▶ outputs/extraction/
                                        │            main_gamma_params_table.csv / main_frame_deviations.npz / ...
eye_metrics_by_condition.csv ───────────┼──gbf.py gate(①)──▶ state_manipulation/  ← 主分析门槛(n=19)
                                        │                        │ included_subjects.csv
                                        ▼                        ▼
                    gbf.py build(②③④⑤⑥⑦⑧⑨的统一输入)
                                        │
                                        ▼  operator/operator_features_n19.csv + _n20.csv
   ┌─────────────┬─────────────┬───────┴────┬─────────────┬──────────────┐
   ▼             ▼             ▼            ▼             ▼              ▼
 compactness  ablation   permutation      mmd        separability     boundary
   (④)          (③)          (⑥)          (⑤)           (⑭)            (⑦)◀─ablation(_n20)+state_manipulation
   ▲             ▲                                         ▲
   │             │                                         │
 GAIPAT JSONL ──gbf.py cross(⑬，主 256/128 + 敏感性 128/64)
 FatigueGuard JSONL（可选，追加 deviation/facial 表征）──────┘（mmd/separability 亦可选读原始 JSONL）

 FatigueGuard JSONL ──gbf.py validity(②，--signals-dir 时附逐帧 confidence 核查)、
                      gbf.py nongaze(⑨)、gbf.py dynamics(⑫)
 extraction/ ────────gbf.py timecourse(⑪)
 eye_metrics CSV + operator_n20 ──gbf.py artifacts(⑧)
 extraction/ (+frequency 可选 +dann 可选) ──gbf.py identity(⑩)
 signals/*.npz + main_frame_deviations.npz ──gbf.py closure(⑮ 逐窗无闭眼)、
                                        gbf.py validframe(⑯ 有效帧核查)
 operator_n19 + gaipat_*_features.csv + main_frame_deviations.npz
                    ──gbf.py eval(⑰ 协议核对+被试级宏平均/macro CI+混淆矩阵+cluster CI+窗长/非重叠敏感性+合格线)
 各产物 CSV ─────────gbf.py figures(4 张主图 → figures/)

 n=20 全样本敏感性：③④⑥ 各以 operator_features_n20.csv 重跑 → ablation_n20/ compactness_n20/ permutation_n20/
 （13 号跨对象 LOSO 由 ablation_n20/ablation_per_subject_loso.csv 第 20 折给出，经 ⑦ --per-subject-loso-n20 回填附录）
```

### 5.1 实验 ↔ 脚本 ↔ 输出目录 对照总表

| 编号 | 实验 | 脚本（scripts/） | 输出目录（outputs/） | 证据链角色 | 分析单元 |
|---|---|---|---|---|---|
| ⓪ | 上游抽取（非实验，公共前置） | `gbf.py extract` | `extraction/` | 全管线统一输入 | 窗口级（产物单元） |
| ① | 状态操纵检验（门槛） | `gbf.py gate` | `gate/` | 数据可信前提 → n=19 | **被试级** |
| ② | 视频眼动估计效度 | `gbf.py validity` | `validity/` | 测量可重复前提 | 窗口级（描述）+ 条件级汇总 |
| ③ | 可区分性·特征消融+LOSO | `gbf.py ablate` | `discriminability/` | 主张1 主证据 + 特征归因 | **被试级宏平均为主**（窗级分类、池化窗级为辅） |
| ④ | 特征紧致性 | `gbf.py compactness` | `discriminability/` | 主张2 主证据 | 窗口级 |
| ⑤★ | MMD 指标对比 | `gbf.py mmd` | `mmd/` | 分布层证据 + 阴性对照 | 混合（窗级度量、被试级检验） |
| ⑥ | 置换检验（方向修正） | `gbf.py permutation` | `discriminability/` | 排除时间伪迹 | 混合（被试内置换 → 被试级推断） |
| ⑦ | 边界发现·逐样本失效 | `gbf.py profile` | `boundary/` | 诚实边界声明（13 号 LOSO 由 n20 第 20 折回填） | **被试级** |
| ⑧ | 头动/眨眼伪迹控制 | `gbf.py artifacts` | `controls/` | 排除伪迹解释 | **被试级** |
| ⑨ | 非注视阴性对照 | `gbf.py nongaze` | `controls/` | 通道特异性 | 混合（窗级特征、条件/被试级检验） |
| ⑩ | 身份混淆统计 | `gbf.py identity` | `boundary/` | 指纹≠身份 | **被试级** |
| ⑪ | 时间进程 | `gbf.py timecourse` | `boundary/` | 排除累积解释 | 混合（窗级斜率、被试级检验） |
| ⑫ | 眼动动态 | `gbf.py dynamics` | `boundary/` | 增量特征 | 混合（窗级特征+LOSO、被试级 dz） |
| ⑬ | 跨数据集 GAIPAT | `gbf.py cross` | `cross_dataset/{w128_s64,w256_s128,w256_s256,w128_s128}/` | 外部效度（主 256/128 池化 94.7%，128/64 敏感性，256/256、128/128 非重叠敏感性；合格线按被试级宏平均≥85%） | **被试级宏平均为主**（同 ③） |
| ⑭★ | 联合分离性（置信椭圆） | `gbf.py separability` | `separability/` | 主张1 可视化 + 通道特异性 | **被试级为主** + 窗口级附录 |
| ⑮★ | 逐窗无闭眼敏感性 (D4) | `gbf.py closure` | `controls/` | 闭眼污染控制（openframe 主变体） | **被试级**（窗级特征→被试级 Δ + 置换） |
| ⑯★ | 有效帧核查 (D4) | `gbf.py validframe`（+`gbf.py validity --signals-dir`） | `validity/`、`validity/full_validframe_closed_eye_check.csv` | "valid=100% 为何/闭眼帧是否有效"核查 | 帧级（描述） |
| ⑰★ | 评估严谨性 (D6-7) | `gbf.py eval` | `discriminability/` | GAIPAT 协议核对 + 混淆矩阵 + 被试级宏平均/macro CI + cluster bootstrap CI + 窗长/非重叠窗敏感性 + 合格线判定 | **被试级宏平均为主**（池化窗级为辅，两种被试级 bootstrap CI） |
| ⑱★ | 身份探针 (P0, 20261124) | `gbf.py identity-probe` | `boundary/` | 量化特征的身份可预测性，回应"一致性=身份指纹投影"最强替代解释 | **被试级宏平均 ID-Acc**（被试内分块 5 折×5 重复 + purge） |
| ⑲★ | 校准点真值验证 (P0, 20261124) | 上游 `FatigueGuard-Preprocess/scripts/calibration_truth_validation.py`；TF 敏感性 `gbf.py tf` | 上游 `FatigueGuard-Preprocess/outputs/calibration_truth/`、`sensitivity/tf_asymmetry/` | 构念效度：测量误差底噪 vs 状态效应量级；4 点残差 + LOPO 保守上界 |  session 级（被试内配对 alert/sleepy） |
| ⑳★ | 统一三通道对比 (P0, 20261124/27 合并) | 上游 `extract_eye_window_features.py --grids ...` → 网格 CSV（数据接口）；本仓库 `gbf.py channels`（共享层 `channel_metrics.py`） | `discriminability/` | GBF/facial/eye 同口径同网格：可区分性 LOSO（n19+n20）、方向一致性、紧致性 Fisher/落簇、SR/椭圆对比图、MMD；eye 逐特征+组合报告并带稀疏标记与循环性声明 | **被试级**（LOSO/SR 为证据重心） |
| — | 4 张主图定稿 (D10) | `gbf.py figures` | `figures/` | 消融条形/置换分布/跨数据集对比（紧致椭圆复用 ⑭） | — |

> **LOSO 主准确率统计单元（导师 20261120）：被试级宏平均为主、池化窗级为辅。**每被试 LOSO 准确率等权平均（宏平均）/中位数 + 宏平均 AUC（SVM 决策分数）回答"新被试的平均表现"；池化窗级准确率受窗重叠影响、窗数多的被试权重偏大，仅作辅助口径（历史数值 83.7%/94.7% 均为池化口径，保留对照）。主统计量配 macro bootstrap 95% CI（均匀重采样被试准确率），池化口径配被试级 cluster bootstrap CI（重采样被试后池化其窗）。非重叠窗（stride=window）作敏感性对照。**合格线按被试级宏平均判定**：GAIPAT time ≥85%；FG time 较池化 83.7% 下降 ≤5pp（下限 78.7%）。实测数值见 [outputs/experiment_report.md](outputs/experiment_report.md)（③⑬⑰ 产物含 `subj_macro_acc/subj_median_acc/subj_macro_auc/macro_ci_*` 列）。
> 运行顺序：⓪ → ① → （operator build）→ ③④⑥② → ③④⑥(n20) → ⑦⑬(GAIPAT_WINDOW_GRIDS 各网格) → ⑰ → ⑤⑭ → ⑨⑩ → ⑧⑪⑫ → ⑮⑯ → 主图 → ⑱身份探针 → TF 敏感性（RUN_TF_SENSITIVITY）→ ⑳统一三通道对比（含窗长敏感性）；`run_all.sh` 一键跑全部（失败只告警不中断）（见 §6）。**与上游 FatigueGuard-Preprocess 零代码耦合**：唯一接口是上游 eye-metrics 输出目录（condition CSV / signals npz / eye_window_features_w{W}_s{S}.csv）；⑲ 校准真值验证在上游独立运行。窗长网格直接在 run_all.sh 顶部数组编辑（FG_WINDOW_GRIDS / GAIPAT_WINDOW_GRIDS），不走命令行。
> **样本口径**：除 ①（门槛，n=20 决策）、⑦（边界，含 13 号做附录画像）与 ⑧ 的全样本敏感性外，所有分析一律 `--include-subjects included_subjects.csv` 过 n=19 门槛——**包括读原始 JSONL 的通道**（⑤ 的 deviation/facial 表征、⑭ 的面板、⑨、⑩），否则会出现 19 人的 GBF 面板旁边摆 20 人的阴性对照。

### 5.2 逐实验说明（意义 / 流程 / 判读 / 输出文件逐一对应）

#### ⓪ 上游抽取 ｜ `gbf.py extract` → `outputs/extraction/`
- **单元**：窗口级（产物为逐窗表，供所有下游使用）。
- **意义**：非实验，公共前置。把原始 JSONL 变成全管线共用的两张中间产物，保证所有实验用**同一窗口网格、同一偏差信号定义**。
- **流程**：遍历 `{subj}_{task}_{state}.jsonl` → `compute_gbf_features` 取逐帧偏差（`deviation_px_after_calibrate`，缺失回退"校准注视点-最近目标距离"）→ 滑窗 Gamma MLE（k̂/θ̂）+ σ/IQR + KS 拟合优度 → 逐窗参数表；逐段偏差原样存入 npz（供算子频域特征与拼表）；(被试×状态) 聚合拟合 → 聚合表；面部逐窗 PCA → 阴性对照特征；`main_extraction_summary.json` 记录质量计数。
- **输出**（`outputs/extraction/`）：
  - `main_gamma_params_table.csv` — 逐窗 Gamma 参数表（下游 ⑩⑪ 与算子构建的输入）；
  - `main_gamma_params_aggregated.csv` — (被试×状态) 聚合 Gamma 拟合表；
  - `main_frame_deviations.npz` — 每段逐帧偏差序列（算子频域特征/D_alert 的原始窗口来源）；
  - `main_facial_pca_window_features.csv` — 面部逐窗 PCA 特征（⑨/补充材料用）；
  - `main_extraction_summary.json` — 抽取质量计数（段数/窗数/无效帧）。
- **注意**：窗口网格来自本脚本 CLI 默认值（256/128），**不读** `focus_operator.yaml`（见 YAML 头部注释）。

#### ① 状态操纵检验（主分析门槛）｜ `gbf.py gate` → `gate/`
- **单元**：**被试级**（逐被试配对判定；n=19/20）。
- **意义**：证明"低专注"确实被诱导出来——用**独立于视频注视通道**的客观眼动指标（PERCLOS/眨眼率/长闭眼/虹膜遮蔽）做配对检验。这是 n=19 主分析合法性的前提；未通过者剔除。
- **流程**：读眼动仪导出 `eye_metrics_by_condition.csv`（每 被试×难度×状态 一行）→ 逐被试逐指标配对比较（低 vs 高）→ 通过/未通过判定 → 通过率 ≥80% 判 MAIN_ANALYSIS → 产出纳入名单。
- **判读**：all/easy/hard 条件 95–100% 通过 → 门槛通过（13 号未过 → 附录单列）。
- **输出**（`state_manipulation/`）：
  - `per_subject_pass.csv` — 每被试各指标通过情况（⑦ 边界发现也读它）；
  - `manipulation_stats.csv` — 各客观指标×条件的组级统计；
  - `included_subjects.csv` — **n=19 主分析名单**（operator build 的 `--include-csv`）；
  - `manipulation_summary.json` — 门槛决策与配置快照。

#### ② 视频眼动估计效度 ｜ `gbf.py validity` → `validity/`
- **单元**：窗口级度量 + 条件级汇总（描述性，无跨被试推断）。
- **意义**：证明"视频估计注视"这条**测量链**本身可重复（有效帧占比、分半信度），是所有下游特征的测量学前提。
- **流程**：直接读 FatigueGuard JSONL → 每条件统计有效帧占比（confidence≥0.5 且注视/偏差有限）→ 对 σ/IQR/LF 按时间分半做分半信度 → 汇总。**传 `--signals-dir` 时追加 D4 有效帧核查**：把 `signals/*.npz` 逐帧 EAR→occlusion（`occ=clip(1−ear/ear_ref,0,1)`，`ear_ref=mean(iris_d_ref/eye_w_ref)`，闭眼=occ≥0.5，与上游 perclos_50 corr=0.978）按 ±1 帧偏移对齐到 JSONL 帧，输出 `full_validframe_closed_eye_check.csv`（闭眼/睁眼分组：valid 比例、confidence 中位/IQR/min、conf≥0.5 比例、坐标有限比例 + missing_confidence 诊断）。
- **判读**：有效帧占比 19/19 = 1.00；分半信度**实测**（Pearson r）σ/IQR/LF = 0.889/0.861/0.894（all）、0.927/0.886/0.914（easy）、0.895/0.860/0.812（hard），Spearman-Brown 折算整长度为 0.94/0.93/0.94、0.96/0.94/0.95、0.94/0.92/0.90 → 测量可重复；**不要**写成"三指标全部 ≥0.90"，半卷 Pearson 里 IQR 与 hard 的 LF 未达 0.90。RMSE 为**校准后偏差的 RMS 代理**（中位 367.7 px，范围 192.7–889.7），不是眼动仪式留出校准 RMSE，`calib_rmse_is_proxy=true`；换算成视角需要屏幕几何参数（§10 待填）。
- **D4 核查结论（服务器实测，n=19，690,153 帧、闭眼 26.6%）**：闭眼帧 **valid=1 比例=1.0000、confidence 中位 0.9996（IQR 0.0006、min 0.9909）、conf≥0.5 比例=1.0、缺失 confidence 比例=0.0**，坐标有限比例=1.0 → **闭眼帧确实被算作有效**；valid_ratio=1.000 的根因是**估计器在闭眼时并不降低置信度、仍输出有限注视点**（并非"缺失 confidence 被当作通过"——该 NaN-pass 规则在本数据不触发）。有效性门对闭眼无拦截力 → 闭眼污染必须靠 ⑮ 逐窗无闭眼敏感性处理。闭眼帧偏差中位 467 px vs 睁眼 265 px（池化中位差约 202 px）。
- **输出**（`validity/`）：`full_validity_by_condition.csv`（各条件有效帧占比/置信度统计）、`full_split_half_reliability.csv`（σ/IQR/LF 分半信度）、`full_validframe_closed_eye_check.csv`（D4 闭眼核查，需 `--signals-dir`）、`validity_summary.json`（含 `closed_eye_validity` 块）。

#### ③ 可区分性·特征消融 + LOSO ｜ `gbf.py ablate` → `discriminability/`
- **单元**：**被试级宏平均为主**（每被试 LOSO 准确率等权）+ 池化窗级为辅；窗级训练/预测，LOSO 折与泛化主张在被试级（导师 20261120 口径）。
- **意义**：核心主张"可区分性"的**主证据**，同时回答"哪些特征组真正携带跨对象信息"（特征归因）。
- **流程**：读 `operator_features_n19.csv` → 对 8 个特征组（time / total_power / freq_abs / norm_spectral / d_alert_abs / d_alert_norm / d_alert / all）× 3 模式（all/easy/hard）训练**窗级线性 SVM**（C=1）→ **LOSO 19 折**（z-score 用训练折统计量，无泄漏）→ 汇总**被试级宏平均/中位准确率 + 宏平均 AUC（decision_function 分数，单类别被试不计入 AUC）+ 池化窗级准确率/AUC（辅）** + 每折/每被试准确率（acc_high/acc_low）与 AUC。消融网格由 `focus_operator.ablation_subsets()` 自动补全：**表内每个可用特征单列**（13 个）+ **后向删除** `all_minus_<组>`，共 23 个 subset × 3 模式 = 69 行，与 ④⑬ 同口径。
- **判读**（all 模式；**主口径=被试级宏平均，20261120 实测**：time 83.7%（中位 85.6%、AUC 0.937、macro CI [80.1,87.4]）、all 85.7%（中位 88.1%、AUC 0.947）；合格线 time 宏平均 ≥78.7% → 较池化下降 0.0pp，达标。以下单特征/后向数值两口径几乎重合）：time 83.7%、all 85.7% → 可区分成立；norm_spectral 56.8%、d_alert_norm 57.8% ≈ 随机 → 两组无独立跨对象信息（与 ⑤⑥ 互证）。**单特征归因**（描述性、未校正）：σ 78.2% / IQR 69.0% / θ 63.1% / **k 53.1%≈随机** → "σ 主、IQR 次、θ 支持、k 仅辅助"在单特征层面成立；谱形 LF_frac 56.9% / MF_frac 56.7% ≈ 随机。**频带单特征**：abs_MF 77.2%、abs_TOTAL 75.0%、abs_NOISE 75.0%、abs_LF 67.6%、abs_ULF 59.4%——绝对功率≈整体幅度的代理（与已证伪的"频域重分配"一致，不构成频段特异信息）。**后向删除**：去掉 time 整组 LOSO −6.7pp（83.7→79.0 与全特征 85.7 比），去掉 freq_abs +0.1pp、freq_frac −0.3pp、d_alert −0.3pp → 三类辅助组去掉都不掉分。
- **输出**（`ablation/`）：
  - `ablation_loso.csv` — 各特征组×模式的 LOSO 结果：`subj_macro_acc/subj_median_acc/subj_macro_auc/n_auc_subjects`（主）+ `accuracy/pooled_auc`（辅）+ `fold_acc_mean/fold_acc_std`（兼容旧列名，fold_acc_mean≡subj_macro_acc）；
  - `ablation_per_subject_loso.csv` — 每被试逐折表现（accuracy/acc_high/acc_low/**auc**；**⑦ 边界发现的输入**）；
  - `ablation_summary.json` — 基线（time-only）与各组增量 + `statistical_unit` 口径声明 + `subject_level_primary`（time/all 的被试级主统计量）。

#### ④ 特征紧致性 ｜ `gbf.py compactness` → `discriminability/`
- **单元**：**窗口级**（Fisher/轮廓/LOSO 落簇/vs 随机均在窗口上；vs 随机的标签打乱也在窗级）。
- **意义**：核心主张"紧致性"的**主证据**：同一状态不同对象的窗特征聚成紧簇、两态分离、且显著优于随机标签。
- **流程**：读 operator 表 → 逐特征组 z-score → Fisher 比（类间距²/类内均方散布）、轮廓系数（按状态标签，采样 5000）、**LOSO 质心落簇**（留一被试建两态质心，held-out 被试每窗归最近质心：准确率 + margin）、**两种置换**：① 窗口级打乱标签（`fisher_p_vs_random`，描述性——窗内嵌套在被试里，属伪重复）；② **被试级整对标签互换**（`fisher_p_subject_swap`，配对设计的符号翻转，置换单元=被试，**这才是推断用的 p**）。消融网格与 ③ 同样自动补全：13 个单特征各算 1-D Fisher/轮廓/落簇 + 4 个 `all_minus_<组>`，共 22 subset × 3 模式。
- **判读**：被试级置换 p ≤0.003（除 **k：p=0.076 不显著**、θ/LF_frac/MF_frac/freq_frac p≈0.002–0.003）、LOSO 落簇 all 76.5% / time 73.3% / sigma 76.9% → 紧致成立；freq_frac 落簇 57.2% 最弱 → 与 ③ 互证。**注意读法**：Fisher 的置换 p 只说明"状态标签确实携带几何信息"，近随机子集（LF_frac/d_alert_norm）也能拿到显著 p 而落簇只有 57%——**跨对象结论以落簇率与 ③ 的 LOSO 准确率为准，p 不作独立主张**。单特征紧致性排序 σ(2.12) > abs_MF(1.09) > abs_TOTAL(1.02) > d_alert_abs(0.98) > IQR(0.92) > … > k(0.047)，与 ③ 的单特征 LOSO 排序一致。
- **输出**（`compactness/`）：`compactness_metrics.csv`（各特征组×模式全部紧致性指标）、`compactness_per_subject.csv`（每被试落簇准确率）、`compactness_summary.json`。

#### ⑤★ MMD 指标对比 ｜ `gbf.py mmd` → `mmd/`
- **单元**：**混合**——MMD 度量在窗口分布上，推断（Wilcoxon/t）在被试级（19 对）。
- **意义**：**分布层面**的度量（与 ③④ 的几何度量互补）：横向对比"GBF 特征 vs 其源信号（偏差距离）vs 面部阴性对照"——证明 GBF 特征比源信号更紧致可分、面部对照不可分。
- **流程**：算子表表征（gbf_core=[σ,IQR] / gbf_time=[σ,IQR,θ,k] / **单特征基线 sigma / iqr / theta / k** / d_alert_abs / d_alert_norm / norm_spectral / all=13 维拼接）逐列 z-score → 每 (数据集×模式×表征) 一个 median-heuristic 带宽 → 每被试每状态：intra=MMD(该被试窗，同态其他被试窗 LOO)、inter=MMD(该被试窗，对状态 pooled)、sep=inter÷intra → 每状态配对 Wilcoxon + t；`--data-root/--gaipat-root` 追加**原始 JSONL 表征**（deviation=逐窗偏差距离 [mean,std]，即 GBF 源信号；facial=面部 140 维阴性对照）；GAIPAT 读其算子表。
- **判读**：gbf_core sep≈3.1(FG)/3.5(GAIPAT)、inter>intra 95–97%、p<1e-4 → 分布置上成立；面部 sep≈1（不可分）；谱形/d_alert_norm 最低且 FG 不显著。**deviation/facial 两表征已过 `--include-subjects` n=19 门槛并在服务器重跑落库**（facial sep 0.972、p=0.0955 NS；deviation intra 0.337 → gbf_core 0.226）。
- **输出**（`mmd/`）：
  - `per_subject.csv` — 每被试×状态×表征的 intra/inter/sep；
  - `summary.csv` — 各 (dataset, mode, representation, state) 汇总（**每表征两行：high_focus / low_focus**，日志只打印 low_focus 行）；
  - `summary.json` — 配置与 headline（all 模式 low_focus）；
  - `separability_bars.{png,pdf}` — 各表征 sep 对比条形图。
- **注意**：deviation/facial 两组行**需要传 `--data-root/--gaipat-root`**，缺省时 CSV 中不存在；这两条原始 JSONL 通道同样过 `--include-subjects`（n=19），否则会出现 19 人 GBF 面板旁摆 20 人阴性对照（13 号只在门槛/边界里作为 n=20 设计出现）。

#### ⑥ 置换检验（方向修正）｜ `gbf.py permutation` → `discriminability/`
- **单元**：**混合 → 被试级**——被试内窗标签置换产生每被试 Δ；组级检验在被试级聚合。
- **意义**：排除"时间顺序/任务结构"替代解释：若把条件标签打乱后效应消失，则效应真实。
- **流程**：读 operator 表 → 每被试每统计量 Δ=mean(低专注窗)−mean(高专注窗) → **被试内**打乱条件标签（保持各条件窗口数）重算 Δ ×10000 → 单尾上侧 p；组级 Δ=各被试 Δ 的均值 + 各被试同步置换。
- **判读**：σ/IQR/abs_TOTAL/d_alert_abs 组级 p=1e-4 且 **19/19 同向** → 效应真实非时间伪迹；d_alert_norm NS（与 ③⑤ 一致）。
- **输出**（`permutation/`）：`permutation_direction.csv`（逐被试 + GROUP 行）、`permutation_summary.json`。

#### ⑦ 边界发现·逐样本失效 ｜ `gbf.py profile` → `boundary/`
- **单元**：**被试级**（逐被试画像与失效案例）。
- **意义**：算子在**哪些人/哪些条件**失效——诚实、可解释的边界声明（论文 Boundary 段直接取材）。
- **流程**：读 **n20** 算子表（含 13 号）+ `ablation/ablation_per_subject_loso.csv`（n=19 主口径每被试 LOSO）+ **`--per-subject-loso-n20 ablation_n20/ablation_per_subject_loso.csv`**（n=20 敏感性 20 折，用于回填 13 号）+ `state_manipulation/per_subject_pass.csv` → 逐被试画像与失效旗标（θ 方向反转 / LOSO 错分 / 操纵未过）→ 失效案例表 + 失效模式聚类 → 自动生成边界陈述文档；`loso_source` 列区分 n19/n20 来源。
- **判读**：仅 04（θ 反向）+13（操纵）失效；σ 零反向、LOSO 零错分；**13 号跨对象 LOSO 不再是 NaN——由 n=20 第 20 折补算 = 91.4%**（acc_high 97.8%/acc_low 84.9%，`loso_source=n20`）→ 13 号能被其余 19 人模型正确分类，"排除仅因门槛、非算子失效"有直接数据支撑；失效集中于"弱失稳+高基线波动"簇 → 边界窄且可解释。
- **输出**（`boundary/`）：`profile_per_subject.csv`、`profile_failure_cases.csv`、`profile_failure_modes.csv`、`profile_statement.md`（可直接入论文附录）、`profile_summary.json`。

#### ⑧ 头动/眨眼伪迹控制 ｜ `gbf.py artifacts` → `controls/`
- **单元**：**被试级**（逐被试 Δ 相关与分半）。
- **意义**：排除"σ 抬升是眨眼/头动伪迹"的替代解释。
- **流程**：读眼动 CSV + 算子表（**默认 n19 + `--include-subjects`**；不传门槛文件即为 n=20 全样本敏感性）→ 每被试 Δσ vs Δ眨眼率相关；按**每个**伪迹指标的变化量中位数分半，各自的低变化半组做符号检验（blink / perclos / closure 三行都进 `artifact_summary.json`，不再是手工补算）。
- **判读**（n=19 重算）：Δσ 中位 +75.9 px、19/19 为正；Δσ vs Δ眨眼 ρ=−0.12 (p=0.62) 无关，vs ΔPERCLOS ρ=+0.47 (p=0.044)、vs Δ长闭眼 ρ=+0.65 (p=0.0026) 显著共变（如实报告：长闭眼本身是低专注的行为表现，与 σ 同源）；三个低伪迹变化半组均 **10/10 Δσ>0**（中位 +78.2/+69.1/+69.1 px，p=9.8e-04）→ 控制后效应仍在，**非眨眼伪迹**。
- **输出**（`artifact_control/`）：`artifact_control.csv`（逐被试）、`artifact_summary.json`。

#### ⑨ 非注视阴性对照 ｜ `gbf.py nongaze` → `controls/`（已落库，n=19）
- **单元**：混合——窗级特征，检验在条件/被试级。
- **意义**：通道特异性——**只用面部外观**（facial_landmark_35，不含任何注视/头姿字段）应无法区分状态；它与 ⑤⑭ 的面部面板互为补充（此实验做完整统计，⑤⑭ 是并排可视化）。
- **流程**：读原始 JSONL（**过 `--include-subjects` n=19 门槛**）→ 逐窗面部特征 [mean,std] → 条件间 Δ + 窗级 LOSO + 多重比较校正。
- **判读**：面部外观跨对象 LOSO all 52.6% / easy 57.9% / hard 52.7%（随机 50%），逐指标 Δ 经 Bonferroni/FDR 校正后全不显著（easy pc1 原始 p=0.029 → 校正后 0.058 NS，只写"未过校正的弱趋势"）→ 注视通道特异性成立。与 ⑭ 面板、⑤ facial 三处独立测量互证。
- **输出**（`nongaze/`）：`nongaze_window_features.csv`、`nongaze_delta.csv`、`nongaze_loso.csv`、`nongaze_mc_correction.csv`、`nongaze_summary.json`。

#### ⑩ 身份混淆统计 ｜ `gbf.py identity` → `boundary/`（已落库，n=19）
- **单元**：**被试级**（混合模型的随机效应即被试）。
- **意义**：量化"指纹≠身份"——状态效应是否被被试身份混淆（如实报告，不声称高度解耦）。
- **流程**：读 `extraction/main_gamma_params_table.csv`（过 `--include-subjects` → n=19）→ 时域逐被试配对统计 + 线性混合模型（statsmodels 缺失时回退被试内估计量）→ 可选读 `frequency/band_tests.csv` 做多重比较校正、可选读 legacy `dann_results.csv` 报 ID-Acc 基线（缺失即跳过）。n=19 门槛下实测：σ paired p=3.8e-06、dz=3.01、19/19 同向；IQR p=3.8e-06、dz=2.06；θ p=3.8e-05、dz=1.33、18/19（θ 的例外即 ⑦ 的 04 号，两处已对上）。混合模型在本机 statsmodels 缺失时回退被试内固定效应（窗级自由度，伪重复）→ 附录以**配对检验 + 同向计数**为准，混合模型点估计仅作参照。
- **输出**（`identity/`）：`identity_stats_paired.csv`、`identity_stats_mixed.csv`、`identity_stats_id_acc_intake.csv`（可选）、`identity_stats_multiple_comparisons.csv`（可选）、`identity_stats_summary.json`。

#### ⑪ 时间进程 ｜ `gbf.py timecourse` → `boundary/`
- **单元**：**混合**——窗级拟合时间斜率，组检验在被试级（n=19 个斜率）。
- **意义**：排除"纯累积/习惯化"解释——σ 抬升不是随时间线性累积，而是持续性状态差异。
- **流程**：读 `extraction/` 的逐段偏差 → 段内时间分桶 → 每被试 σ 时间斜率 → 组级检验 + 中位轨迹图。
- **判读**：σ 时间斜率 NS（非纯累积）+ cv_within 下降 → 持续性抬升。
- **输出**（`timecourse/`）：`timecourse_slopes.csv`（逐被试斜率）、`timecourse_summary.json`、`figures/fig_timecourse_trajectory.{pdf,png}`（中位轨迹图）。

#### ⑫ 眼动动态 ｜ `gbf.py dynamics` → `boundary/`
- **单元**：**混合**——窗级特征与 LOSO，效应量 dz 在被试级。
- **意义**：动态特征（眼速/注视时长/切换率）的组间差异与对 LOSO 的独立增量（P1 增量实验）。
- **流程**：读原始 JSONL 重建注视点 → 逐帧速度 → 逐窗动态特征 → 与 operator 表合并 → 组间比较 + "time vs time+dynamics" LOSO 增量。
- **判读**：眼速 209→653 px/s（dz=2.85，↑19/19）、LOSO +8.4pp → 增量成立；注视时长/切换率待调阈值重测。**定稿：`dynamics` 不并入算子 v1.0**（依赖逐帧速度阈值解析），本实验改作"算子外增量证据"进补充材料；核心算子保持无阈值的时域分布统计量（见 §4）。
- **输出**（`dynamics/`）：`dynamics_features.csv`、`dynamics_tests.csv`、`dynamics_increment.json`。

#### ⑬ 跨数据集 GAIPAT ｜ `gbf.py cross` → `cross_dataset/{w128_s64,w256_s128,w256_s256,w128_s128}/`
- **单元**：**被试级宏平均为主**（同 ③：窗级分类、被试级 LOSO 折、池化窗级为辅）。
- **意义**：外部效度——**同一算子/同一超参**换数据集（人群/任务/构念/单位全变）是否仍成立；不成立也不否定算子，只收窄边界。
- **流程**：读 GAIPAT JSONL（`{subj}_{task}_{step}_{event}_{block}_{label}.jsonl`；label 1=专注→alert、0=分心→fatigue、2/3 丢弃）→ 逐试次 `deviation_cm` → **主网格 W=256/S=128（与 FatigueGuard 主分析同窗；短试次下每段约 1 窗、共 721 窗）→ `cross_dataset_w256/`；短试次敏感性 W=128/S=64（2156 窗）→ `cross_dataset/`；非重叠窗敏感性 W=256/S=256 与 W=128/S=128（stride=window，导师 20261120）→ `cross_dataset_w256_nonoverlap/`、`cross_dataset_w128_nonoverlap/`** → 与 FatigueGuard 完全相同的特征定义（YAML bands/spec_band）→ LOSO（**被试级宏平均/中位 + 宏平均 AUC 为主，池化窗级为辅**）+ 紧致性，消融网格用同一个 `ablation_subsets()` **补全到与 ③ 完全同口径**（全部可用特征的单特征 + `all_minus_<组>` 后向删除 + total_power/freq_abs/norm_spectral/d_alert 组行），紧致性同样带被试级标签互换 p → 边界文档（含合格线判定）。
- **判读**：**主网格 256/128 时域池化 LOSO 94.7%**（σ 94.9%、紧致 σ Fisher 8.36/落簇 92.7%）；128/64 短试次 84.3%（σ 81.2%、σ Fisher 2.38/落簇 79.7%）作敏感性 → 跨数据集泛化成立且**不依赖窗长**（详见 ⑰ 窗长/非重叠敏感性）。**以上为池化窗级口径（辅）；导师合格线（20261120）改按被试级宏平均判定：time 宏平均 ≥85% → 实测 92.6%（中位 95.6%、宏平均 AUC 0.991、macro CI [88.6,95.8]，下限亦 ≥85%）达标**（`<grid>_summary.json.pass_line` 与边界 md 自动判定；宏平均 AUC 按 46/62 名两类齐全被试计算）。k 两网格双双不稳（256/128 LOSO 66.4% 但 recall 30/97 偏向；128/64 落簇 46.2% 低于随机）→ "辅助/不稳定"有双重证据。**构念边界**：GAIPAT 是 focused/distracted（分心），≠疲劳性低专注；跨数据集成立≠分布外泛化。
- **输出**（四个网格同构，文件名前缀 `w{W}_s{S}_`）：`<grid>_gaipat_operator_features.csv`（⑤⑰ 读）、`<grid>_loso.csv`（含 `subj_macro_acc/subj_median_acc/subj_macro_auc/pooled_auc` 主辅列）、`gaipat_ablation_per_subject_loso.csv`（每被试准确率/AUC/窗数）、`<grid>_compactness.csv`、`<grid>_boundary.md`（被试级宏平均为主报告 + 合格线）、`<grid>_summary.json`（含 `time_domain_subject_macro_accuracy` 与 `pass_line`）。

#### ⑭★ 联合分离性（置信椭圆）｜ `gbf.py separability` → `separability/`
- **单元**：**被试级为主**（点/椭圆/置换均在被试均值上）+ 窗口级附录（`unit=window`）。
- **意义**：被试级指纹可分性的**直接可视化** + 通道特异性（并排面部阴性对照）。20261012 改版：主证据在被试级（与"跨对象"主张的量词一致，置换严格）。
- **流程**：读 operator 表 → 特征轴取代码顶部全局变量 `GBF_FEATURES`（默认 `[sigma, iqr]`，同族经验统计量，不与 θ/k 混轴；不走命令行）→ 每被试-状态一个**均值点**（19/态，每被试等权）→ 95% 置信椭圆 / SR=D_between/mean(R) / 椭圆重叠（蒙特卡洛）/ **状态标签置换 p（置换对象为被试点）** → 可选 `--data-root` 加面部 pc1/pc2 对照面板 → `--modes`（默认 all/easy/hard）**每模式一张图**。
- **判读**：被试级 SR=3.70(all)/3.04(easy)/4.32(hard)、overlap 15.8–27.5%、perm p=0.001 → 分离成立；**面部阴性对照实测（已过 n=19 门槛）** SR=0.205(all)/0.317(easy)/0.100(hard)、overlap 91.7–100%、perm p 全不显著 → 通道特异性成立。窗口级行（`unit=window`，SR≈1.39/重叠≈49%）仅作附录，**两单元数值不可比**（聚合缩小态内半径）。
- **输出**（`separability/`）：
  - `metrics.csv` — 每通道×模式×**unit**（subject 主证据 / window 附录）的全部指标；
  - `summary.json` — 配置 + per_mode + 通道特异性（subject 级）；
  - `separability_ellipses_{all,easy,hard}.{png,pdf}` — 每模式一张双面板图（图面只画被试级均值点+椭圆，版式对齐旧 fig3：注释框左上、High/Low focus 图例右下、椭圆无图例项）。

#### ⑮★ 逐窗无闭眼敏感性 (D4) ｜ `gbf.py closure` → `controls/`
- **单元**：窗级特征 → **被试级** Δ + 组级置换（推断在被试）。
- **意义**：直接回答"σ/IQR 抬升会不会是闭眼帧混进窗统计造成的"。主分析**不**剔除闭眼帧（valid_ratio=1.000 时有效性门拦不住，见 ⑯）；本实验把 `signals/*.npz` 逐帧 EAR 对齐到逐帧偏差（±1 帧偏移由"闭眼帧使注视估计跳变"数据驱动选择，offset=0，两偏移均报告），按 occ≥0.5 判闭眼，用 `window_time_features(w, valid=open_mask)` 只在**睁眼帧**上重算算子核心。
- **流程**：逐窗输出 closure_frac + 全帧/睁眼帧 σ/IQR/θ/k → 四变体逐被试 Δσ（低−高）：`baseline_allframe`（全帧基线）、`openframe`（**主变体**：全部窗、仅睁眼帧入统计）、`lowclosure_lt5pct`（闭眼<5% 的窗）、`strict_noclosure`（完全无闭眼的窗）→ 符号检验 + 被试内窗标签置换。
- **判读**（n=19）：baseline +81.9 px（19/19，sign p=1.9e-06）；**openframe +59.1 px（中位）/ +73.7（均值）、17/17 同向、sign p=7.6e-06、置换 p=1e-4**；lowclosure +67.8（14/15）；strict +20.7（4/4，仅 6.7% 窗完全无闭眼、功效低，作方向佐证）。→ **剔除闭眼帧后 σ 抬升仍显著：效应不能由闭眼单独解释**；但闭眼+头动共同污染不能完全排除（见 ⑯/⑧ 与边界声明）。闭眼定义与上游 perclos_50 corr=0.978/mae=0.045（同一 occlusion）。
- **输出**（`closure_sensitivity/`）：`closure_window_features.csv`（逐窗）、`closure_per_subject.csv`（四变体逐被试 Δ）、`closure_summary.json`（组级 Δ/两种 p/offset/validation/closed−open 偏差差）。

#### ⑯★ 有效帧核查 (D4) ｜ `gbf.py validframe` → `validity/`（+ `validity/full_validframe_closed_eye_check.csv`）
- **单元**：帧级（描述性）。
- **意义**：核查"为什么有效帧恒为 1.000？闭眼帧是否被算作有效？"——导师点名的必做项。
- **流程**：本地部分（`gbf.py validframe`，读 main_frame_deviations.npz + signals，无需原始 JSONL）：闭眼/睁眼分组的**坐标有限比例**与偏差分布；服务器部分（`gbf.py validity --signals-dir`）：加逐帧 **confidence 中位/IQR/min、conf≥0.5 比例、缺失 confidence 比例**与 valid 分组。
- **判读**（n=19，690,153 帧、闭眼 26.6%）：闭眼帧 dev_finite=**1.0000**、confidence 中位 **0.9996**、缺失 confidence 比例 **0.0** → **闭眼帧确被算作有效**；valid=1.000 的根因是估计器闭眼时仍报高置信度、输出有限点（**不是** NaN-pass 规则）；闭眼帧偏差中位 467 vs 睁眼 265 px（池化中位差约 202 px；⑮ 的 +71.3 px 是逐段平均口径，两者不混用）。
- **输出**：`validframe_check/full_validframe_closed_eye_check.csv` + `validframe_check_summary.json`；服务器版 `validity/full_validframe_closed_eye_check.csv`（含 confidence 列）与 `validity_summary.json.closed_eye_validity`。

#### ⑰★ 评估严谨性 (D6-7) ｜ `gbf.py eval` → `discriminability/`
- **单元**：**被试级宏平均为主**（macro bootstrap CI）、池化窗级为辅（cluster bootstrap CI）；窗级二项 CI 无效（伪重复）。
- **意义**：导师要求"GAIPAT 协议核对、混淆矩阵、置信区间、窗长敏感性"+ 20261120 追加"LOSO 主准确率统计单元说清楚：被试级宏平均为主、池化窗级为辅；主表加被试级宏平均/中位/AUC；非重叠窗敏感性；合格线按宏平均判定"。
- **流程**：① 协议核对——GAIPAT 标签映射（1→高/0→低/2,3 弃）、`deviation_cm`、fps 假设、各窗网格、状态仅 {alert,fatigue}、状态平衡 ±10%、构念=分心≠疲劳；② 主表——每 subset 的**被试级宏平均/中位准确率 + 宏平均 AUC + macro bootstrap 95% CI（主）**，池化混淆矩阵 2×2 + recall/precision/F1/平衡准确率 + 池化 accuracy/AUC + cluster bootstrap CI（辅）；③ 窗长/非重叠敏感性——FG 用 `extract_operator` 在 128/64、256/128、512/256（重叠）与 **128/128、256/256、512/512（非重叠，stride=window）**重建时域特征重跑 LOSO，GAIPAT 用四网格特征表（含 256/256、128/128），`overlap` 列标记；④ **合格线判定**——GAIPAT time 被试级宏平均 ≥85%；FG time 被试级宏平均较同 run 池化 time 下降 ≤5pp（池化参考 83.7% → 宏平均下限 78.7%），结论写入 summary/md。
- **判读**：主口径=被试级宏平均；合格线 FG time 降幅≤5pp、GAIPAT time≥85%。实测数值与合格线判定见 [outputs/experiment_report.md](outputs/experiment_report.md)。
- **输出**：`eval_confusion_ci.csv`（主辅双口径全列）、`eval_window_sensitivity.csv`（含 `overlap` 标记与被试级列）、`eval_summary.json`（含 protocol_check、`statistical_unit`、`pass_lines`）、`eval_metrics_summary.md`（§2 主表被试级在前、§3 非重叠对照、§4 合格线判定）。

#### ⑱★ 身份探针 (P0) ｜ `gbf.py identity-probe` → `boundary/`
- **动机**（导师 20261124 补充实验 1；H3 遗留缺口）：跨个体一致性的最强替代解释是"模式携带身份信息，一致性是身份结构的投影"。legacy DANN ID-Acc 口径不一致已弃用，本实验用冻结特征重算。
- **协议**：字面 LOSO 不可行（留出被试 ID 类别训练未见 → acc 恒 0，见 legacy/scripts/linear_probe_identity.py 注释）。采用**被试内非重叠分块 5 折×5 重复**：block_id=window_start//256，层 (subject,state,task) 内洗牌轮转发牌；跨块边界的窗若两 blocks 折号不同则 **purge**（W256/S128 仅相邻窗共享帧，purge 后训练/测试帧区间严格不相交，测试断言）。19 类线性 SVM（C=1、训练折 z-score，与状态判别同口径）。
- **统计**：被试级宏平均 ID-Acc（每 ID recall 等权）+ macro bootstrap CI；置换零分布=**窗口级 ID 标签置换**（(state,task) 层内、保持标签计数；被试级整体双射是退化零假设——ID-Acc 对一致的类别重命名不变），200 次；chance=1/19。分 all/alert/sleepy 三 scope（态内身份可解码性）。
- **判读**：ID-Acc 大概率显著高于 chance——如实报告，不压数据。落点 Discussion："模式携带可量化身份信息（ID-Acc=XX%），但状态信号被试内可重复（d_z=3.006、19/19）且 LOSO 状态迁移 83.7% → 跨个体一致性不是身份结构的投影"。**不声称身份解耦**。
- **输出**：`per_subject.csv`、`folds.csv`、`summary.json`（per_scope、perm_p、state_loso_reference）。

#### ⑲★ 校准点真值验证 (P0) ｜ 上游 `calibration_truth_validation.py` → 上游 `FatigueGuard-Preprocess/outputs/calibration_truth/`
- **动机**（导师 20261124 补充实验 2；构念效度）：所测是"人的注视"而非 L2CS 输出伪迹。数据自带零成本金标准——标定阶段被试注视 4 个已知屏幕角点（10%/90%），估计落点 vs 真值距离 = 测量误差底噪，与 Δσ+86.05px 对照量级。
- **代码归位上游**：读的全是上游原始数据（Calibration.csv/STransG/stats.txt），复用同目录 `calibration_session_error.py`，拟合核抄自同目录 `homtransform._fitSTransG` L278-298（`refit_stg_delta_mm` 为抄写自检，存档矩阵可能来自 SFM 变体，偏差大时如实报告）→ 零跨仓库依赖，服务器只需 `--data-root` 一个输入。
- **流程**：4 点残差为 **in-sample**（存档 STransG 就用这 4 点拟合），另做 **LOPO**（3 点拟合/1 点测试）作保守上界；去离群 mean±1σ、median gaze、px/mm 换算与上游同口径。
- **TF 不对称敏感性（可选加固，主结果不重跑）**：冻结预处理中 TF 校准网络仅 alert 生效、sleepy 直通（状态相关增益差异）。`gbf.py extract --deviation-field deviation_px_before_calibrate` 重抽取（两状态同一几何链；缺字段帧跳过并计数、禁止静默回退 after；输出目录自动加后缀保护冻结产物）→ `gbf.py tf --before-gamma-table ...` 对比 before/after 的 Δσ，两预案写入 summary。
- **运行（两仓库独立）**：上游目录里 `python scripts/calibration_truth_validation.py --data-root <原始DATA树> --output <输出目录>`；TF 敏感性在 GBF 一键里设 `RUN_TF_SENSITIVITY=true`（自动 before-calibrate 重抽取 + 对比）。
- **限制口径**：几何链两状态同一，本验证不受 TF 影响；无观看距离记录只报 px；未与眼动仪级设备全场景对标。
- **输出**：`per_session.csv`（full_p1..4_px / lopo_p1..4_px / refit_stg_delta_mm）、`summary.json`（配对 alert/sleepy、methods_caveats）；敏感性另产 `tf_asymmetry_per_subject.csv` + `summary.json`。**数据仅远程**，本地跑合成测试（上游 tests/test_calibration_truth.py + 本仓库 tests/test_tf_asymmetry.py）。

#### ⑳★ 统一三通道对比 (P0) ｜ 上游多网格抽取 + `gbf.py channels` → `discriminability/`
- **动机**（导师 20261124 补充实验 3 + 20261127 合并要求）：GBF/facial/eye 三通道必须在**同一口径、同一窗长**下全面对比，而非各跑各的。原 `focus30_eye_window.py`（eye 单独 LOSO/SR）与 `focus30_window_sensitivity.py`（多通道仅 LOSO）已吸收进本脚本（归档于 `legacy/absorbed_20261127/`），共享纯函数层 `src/analysis/channel_metrics.py` 消除重复。
- **对比电池**（每通道）：可区分性（LOSO 线性 SVM 宏平均+macro CI，n19+n20）、方向一致性（逐特征 Δ+Wilcoxon）、紧致性（Fisher/轮廓/LOSO 落簇）、分离性（被试级 2D SR+置换+椭圆重叠，gbf[σ,IQR]/facial[pc1,pc2]/eye[mean_occ,perclos_50]，出对比图）、MMD（intra/inter/separability，RBF 中位带宽）。eye 逐特征+all4 分别报告，summary 带稀疏标记（blink/closure 窗级稀疏）与循环性声明。
- **零代码耦合**：上游 `extract_eye_window_features.py --grids 256:128,128:64,512:256` **一条命令**产全部网格 CSV（命名 `eye_window_features_w{W}_s{S}.csv`，256/128 另写默认别名），默认共置到 eye-metrics 输出目录；本脚本按命名约定读取，缺网格仅跳过 eye 通道。facial 从 JSONL 按网格重抽+PCA；gbf 从 main_frame_deviations.npz 重建。
- **判读**：窗长越长 LOSO 越高对任何通道都成立；GBF 优势看**同窗长通道间差**。eye 预案：跨个体判据失败（预期）→ 通道特异性成立；通过 → 降调"部分信息共享"。
- **输出**：`discriminability.csv`、`direction.csv`、`compactness.csv`、`separability.csv`、`mmd.csv`、`ellipses_{W}_{S}.png`、`summary.json`（循环性声明/预案判定/eye 特征可靠性标记）。

#### 说明：旧版椭圆（已归档，未改动）
plan-v3 Gamma θ/k 联合椭圆：原 `verify_h1_h2_core.py` → `figures.py::fig3_confidence_ellipses` 用 Gamma θ/k 画椭圆（被试均值点版式，即 ⑭ 现行图面风格的出处），随频域材料留在 `supplementary/`、内容零改动；主线已由 ⑭ 取代。θ/k 与 σ/IQR 方法不同源，故不混轴（见 §4）。

---

## 6. 运行方式

> **数据位置**：真实数据在远程 Linux 服务器；本地无真数据时可用 `mock/` 生成模拟数据做冒烟测试。

**前置**（服务器上，一次性）：
```bash
pip install -r requirements.txt
# ⓪ 上游抽取：JSONL → main_gamma_params_table.csv + main_frame_deviations.npz（窗口网格 256/128 为本脚本 CLI 默认值）
python scripts/gbf.py extract --data-root /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate --output-dir outputs/extraction --seed 42
```

**一键运行整条 GBF 管线**（①门槛 → 算子表 → ③④ → n=20 敏感性[2b]/[3] → ⑥② → ⑦(含 13 号 LOSO 回填)+⑬(两网格+两非重叠网格) → ⑰评估严谨性(被试级宏平均为主+合格线) → ⑤⑭ → ⑨⑩ → ⑫⑪⑧ → ⑮闭眼敏感性+⑯有效帧核查；全部过 n=19 门槛）：
```bash
bash scripts/run_all.sh /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/hongmo_eye_metrics /root/autodl-tmp/shenxy/XDU/Dataset/gaipat/20260723_GAIPAT

RUN_TF_SENSITIVITY=true nohup bash scripts/run_all.sh /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/hongmo_eye_metrics /bigdisk/shenxy/4080_2/Dataset/gaipat/20260723_GAIPAT > results_run_$(date +%Y%m%d).log 2>&1 &


# 第二参数 = 上游 eye-metrics 输出目录（含 eye_metrics_by_condition.csv / signals/ / eye_window_features.csv）；
#           兼容旧用法：传 CSV 文件路径时自动取其父目录。condition CSV 与 signals 默认从该目录派生。
# 环境变量：RUN_EXTRACT=false 复用已有抽取；SKIP_CROSS=true 跳过⑬；STRICT=true 任一阶段失败即中止；
#           RUN_TF_SENSITIVITY=true 跑 TF 不对称敏感性；EYE_CSV/EYE_SIGNALS 可单独覆盖。
# 产物路径全部来自 src/analysis/paths.py，脚本里不再有 outputs 字面量。
# ⑱身份探针自动跑；⑳统一三通道对比自动跑（eye 通道按 eye_window_features_w{W}_s{S}.csv 命名读取，缺网格跳过；上游一条命令 --grids 产全部网格）。
```

**4 张主图定稿**（只读产物 CSV，本地可跑）：
```bash
python scripts/gbf.py figures --base outputs --output-dir outputs/figures
#   fig1 消融条形 / fig3 置换分布（忠实复现 perm_group 零分布）/ fig4 跨数据集对比；
#   fig2 紧致散点/椭圆 = ⑭ 的 separability_ellipses_*.png（复用，不重画）
```

**单独运行某个实验**（示例；⑨⑩ 已并入一键脚本，也可单独复跑）：
```bash
python scripts/gbf.py build --results-dir outputs/extraction \
    --include-csv outputs/gate/included_subjects.csv \
    --output-dir outputs/operator
python scripts/gbf.py mmd --data-root <JSONL_ROOT> --gaipat-root <GAIPAT_JSONL> \
    --eye-metrics-dir <EYE_METRICS_DIR> --channels gbf facial eye \
    --include-subjects outputs/gate/included_subjects.csv
#   算子特征表征默认读 operator_features_n19.csv + cross_dataset/w128_s64_gaipat_operator_features.csv；
#   --data-root/--gaipat-root 追加"偏差距离 + 面部阴性对照"表征（缺省则只跑算子表征）；
#   --include-subjects 同时过滤这两条原始 JSONL 通道，保证与 GBF 面板同为 n=19
python scripts/gbf.py separability --data-root <JSONL_ROOT> --eye-metrics-dir <EYE_METRICS_DIR> \
    --include-subjects outputs/gate/included_subjects.csv \
    --channels gbf facial eye --grids 256:128 128:64 512:256 \
    --conventions frozen battery --pca-fit 19 20      # 两套口径 + 两种 PCA 拟合都出
#   椭圆特征轴在脚本顶部全局变量 GBF_FEATURES 指定（默认 [sigma, iqr]，不走命令行）；
#   --data-root 提供面部阴性对照面板（缺省则只画 GBF 面板）；
#   --modes 默认 all/easy/hard，每模式一张图 separability_ellipses_{mode}.{png,pdf}；
#   主证据（SR/椭圆/置换）在被试级均值点上计算；窗口级仅附录度量（unit=window），不画图
python scripts/gbf.py compactness    # 含全特征单特征消融 + 被试级标签互换置换 p
python scripts/gbf.py nongaze --data-root /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate --include-subjects outputs/gate/included_subjects.csv --output-dir outputs/controls
python scripts/gbf.py identity --results-dir outputs/extraction --include-subjects outputs/gate/included_subjects.csv --output-dir outputs/boundary
# ⑮ 逐窗无闭眼敏感性 / ⑯ 有效帧核查（本地即可跑，读产物 npz，不需原始 JSONL）：
python scripts/gbf.py closure --signals-dir <EYE_METRICS_DIR>/signals \
    --results-dir outputs/extraction --include-subjects outputs/gate/included_subjects.csv
python scripts/gbf.py validframe --results-dir outputs/extraction \
    --signals-dir <EYE_METRICS_DIR>/signals --include-subjects outputs/gate/included_subjects.csv
# ② 服务器版逐帧 confidence 核查（读 JSONL）：
python scripts/gbf.py validity --data-root <JSONL_ROOT> --signals-dir <EYE_METRICS_DIR>/signals \
    --include-subjects outputs/gate/included_subjects.csv --output-dir outputs/validity
# ⑰ 评估严谨性（协议核对+被试级宏平均/macro CI+混淆矩阵+cluster CI+窗长/非重叠敏感性+合格线，读特征表，本地可跑）：
python scripts/gbf.py eval --features outputs/operator/operator_features_n19.csv \
    --include-subjects outputs/gate/included_subjects.csv \
    --gaipat-grid "128_64=outputs/cross_dataset/w128_s64_gaipat_operator_features.csv" \
    --gaipat-grid "256_128=outputs/cross_dataset/w256_s128_gaipat_operator_features.csv" \
    --gaipat-grid "256_256=outputs/cross_dataset/w256_s256_gaipat_operator_features.csv" \
    --gaipat-grid "128_128=outputs/cross_dataset/w128_s128_gaipat_operator_features.csv" \
    --results-dir outputs/extraction
#   FG 窗网格默认 128/64;256/128;512/256;128/128;256/256;512/512（后三个为非重叠对照，--window-grids 可改）
#   GAIPAT 非重叠特征表由 gbf.py cross --window-size 256 --stride 256（及 128/128）生成
```

**本地测试**（无需真数据）：
```bash
python mock/make_mock_fatigueguard.py --output-dir /tmp/mock_fg --n-subjects 6   # schema 一致的模拟 JSONL
python -m pytest tests/ -q                # 活动单元测试（数量以 pytest 输出为准；含 extract_operator 冻结契约、identity_probe、channel_comparison、tf_asymmetry、refactor_contracts）
```

---

## 7. 输出目录（layout v2：一族一目录，2026-11-28）

> **规则**：一个结果族一个文件夹；变化维度用**文件名前缀**表达（`n20_` / `tf_before_` / `w{W}_s{S}_` / `full_`·`local_` / `channels_` / `legacy_`），不再新建子目录。
> 目录唯一真源 `src/analysis/paths.py`；机器可读索引 `outputs/MANIFEST.json`；完整地图与口径登记见 [`outputs/README.md`](outputs/README.md)。

| 目录 | 内容（关键文件） |
|---|---|
| `outputs/extraction/` | `main_gamma_params_table.csv`、`main_frame_deviations.npz`、`main_facial_pca_window_features.csv`、`main_extraction_summary.json`；`before_*` 为未做 TF 校准的同构版本 |
| `outputs/operator/` | `operator_features_n19.csv`、`operator_features_n20.csv`、`operator_build_summary.json` |
| `outputs/gate/` | `included_subjects.csv`（n=19 主分析名单）、`per_subject_pass.csv`、`manipulation_stats.csv`、`manipulation_summary.json` |
| `outputs/validity/` | `full_validity_by_condition.csv`、`full_split_half_reliability.csv`、`full_validframe_closed_eye_check.csv`（11 列，含 confidence）、`local_validframe_closed_eye_check.csv`（6 列）、`validity_summary.json` |
| `outputs/discriminability/` | `ablation_loso.csv` + `ablation_per_subject_loso.csv` + `ablation_summary.json`；`compactness_metrics.csv` / `compactness_per_subject.csv`；`permutation_direction.csv`；`eval_confusion_ci.csv` / `eval_window_sensitivity.csv` / `eval_summary.json` / `eval_metrics_summary.md`；`channels_discriminability/direction/compactness.csv`；`n20_*` 为 n=20 敏感性 |
| `outputs/separability/` | `metrics.csv`（144 行：channel × mode × unit × **convention** × **pca_fit**）、`summary.json`、`ellipses_{frozen,battery}_{all,easy,hard}.{png,pdf}`（frozen 图 4 面板 = GBF / facial19 / facial20 / eye） |
| `outputs/mmd/` | `per_subject.csv`、`summary.csv`（118 行：channel × representation × state × **pool**）、`summary.json`、`separability_bars.{png,pdf}` |
| `outputs/cross_dataset/` | 每网格 6 个文件：`w256_s128_loso.csv`、`w256_s128_per_subject_loso.csv`、`w256_s128_compactness.csv`、`w256_s128_gaipat_operator_features.csv`、`w256_s128_boundary.md`、`w256_s128_summary.json`（`w128_s64` / `w256_s256` / `w128_s128` 同构） |
| `outputs/controls/` | `nongaze_*`（窗口特征/Δ/LOSO/多重校正/summary）、`closure_*`（逐窗/逐被试/summary）、`artifact_*` |
| `outputs/boundary/` | `profile_*`（逐被试画像/失效案例/失效模式/statement/summary）、`timecourse_*` + `fig_timecourse_trajectory.{png,pdf}`、`dynamics_*`、`identity_stats_*`、`identity_probe_*` |
| `outputs/sensitivity/` | `tf_before_operator_*`、`tf_before_ablation_*`、`tf_asymmetry_per_subject.csv`、`tf_asymmetry_summary.json` |
| `outputs/figures/` | `fig1/fig3/fig4`（主图）、`checkpoint_*_{main,before}`（抽取诊断直方图）、`channel_ellipses_256_128.png`；图 2 = `separability/ellipses_frozen_*` |
| `outputs/reports/` | 实验报告、服务器运行日志、树对比报告 |

> 注：合并后的两张表已重跑生成；与旧表逐行等价性（frozen 12/12 行 Δ=0、battery 9/9 行 ≤5e-6、MMD 282/282 格 Δ=0）见 [`docs/outputs_compare_20261128.md`](docs/outputs_compare_20261128.md)。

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

早期 ADFNet / Mamba / DANN / GRL / 对比学习方案（`models/`、`training/`、`utils/`、`data/{dataset,split,gaipat_dataset}`、30 个脚本、5 个测试、`legacy/configs/default.yaml`）已整体归档，**冻结、不接入 `src/` 导入路径**。详见 `legacy/README.md`。与主线唯一的数据级联系：`train_dann_decoupling.py` 产出的 `dann_results.csv` 可被 `gbf.py identity` 可选读取（仅报告 ID-Acc 基线）。3 个旧 MMD 脚本已由此处的 `scripts/gbf.py mmd` 合并取代。

---

## 10. 可复现性（`docs/reproducibility_checklist.md`）

**状态（20261020）**：摄像头型号（笔记本前置 RGB，30 fps，1920×1080）、代码受控访问方式、GAIPAT 数据 URL、参考文献条目已填入交付文档；数据可用性声明模板已备（原始数据私有不可公开；提供去标识化派生数据/汇总统计/分析代码；受控访问需重新取得同意或伦理批准）。**仍待作者补齐、不得虚构**：IRB/伦理豁免判定编号、正式代码仓库 URL/DOI、屏幕几何参数（视角换算用）。逐帧 confidence 核查已在服务器完成（`validity/full_validframe_closed_eye_check.csv`）。

**统计口径**：主分析统一 **n=19**（排除状态操纵未过的 13 号；13 号只在附录单列，其跨对象 LOSO=91.4% 由 n=20 敏感性第 20 折补算、`loso_source=n20`），全样本 n=20 作敏感性另报（`ablation_n20/ compactness_n20/ permutation_n20/`）；正文不得混用 20/20 与 19/19。**过门槛的方式是统一传 `--include-subjects included_subjects.csv`**——读原始 JSONL 的通道（⑤ deviation/facial、⑭ 面部面板、⑨、⑩）也必须过，否则同一张图里 GBF 面板 19 人、阴性对照 20 人。**仍为 n=20 的只有两处设计使然**：① 状态操纵门槛（用全样本决定谁进主分析）、⑦ 边界画像（13 号必须出现在失效个案表里）。**GAIPAT 主网格冻结为 256/128**（池化 time 94.7%；**20261120 起合格线按被试级宏平均判定：time 宏平均 ≥85% → 实测 92.6% 达标**），128/64 为短试次敏感性、256/256 与 128/128 为非重叠窗敏感性（256/256 与主网格逐行一致；128/128 宏平均 78.8%）——正文引用 GAIPAT 数字时须带网格与统计单元（被试级宏平均/池化窗级）标注，不得混用各网格的数。**LOSO 主准确率统计单元：被试级宏平均为主、池化窗级为辅**（导师 20261120；见 §5.1 注），FG time 被试级宏平均合格线为较池化 83.7% 下降 ≤5pp（≥78.7%）→ 实测下降 0.0pp 达标。

---

## 11. 依赖

- **活动 GBF 管线**：`numpy / scipy / scikit-learn / pandas / matplotlib / pyyaml / tqdm / pytest`，`statsmodels` 可选（缺失时混合模型回退到被试内估计量）。见 `requirements.txt`。
- **legacy 深度 track**：额外需 `torch`、`mamba-ssm`（已在 `requirements.txt` 中注释，不影响主线安装）。

---

## 12. 一句话总结

GBF 是一个从注视轨迹提取窗口级 σ/IQR/θ 特征的**跨对象专注算子**（v1.0 已冻结：核心 σ/IQR、支持 θ、辅助 k，确定性入口 `extract_operator()`）：在 FatigueGuard（n=19）上**可区分**（LOSO 84–86%，被试级 bootstrap CI 全远离随机；被试级椭圆 SR 3.0–4.3、置换 p=0.001）、**紧致**（Fisher 在被试级标签互换下 p≤0.003，仅 k 例外 p=0.076；LOSO 落簇 73–77%；MMD separability 显著）、**稳定**（置换 19/19（n=20：20/20）、跨难度/K/窗长一致）、**边界很窄**（仅 04/13 失效，13 号 LOSO=91.4% 已补算）、**闭眼污染已核查并控制**（闭眼帧 100% 有限且 conf≈0.999 → 确被算作有效；剔除后 openframe Δσ+59.1 px、17/17、p=7.6e-6 → 非闭眼伪迹；头动未独立控制如实写为边界）；并在 GAIPAT（62 人，跨人群/任务/单位，主网格 256/128）**泛化成立**（时域 LOSO 94.7%，CI [93.4, 96.0] ≥85% 及格线；混淆矩阵无类别偏向）；核心特征为时域 σ/IQR（主）+ θ（支持）+ k（辅助，单特征近随机、CI 含 50%），频域谱形与 d_alert_norm 无独立跨对象信息（原频域重分配假说已证伪），眼动速度作为**算子外增量证据**报告（不并入算子定义）。结论限定"初步支持 L2 视频眼动估计版"。
