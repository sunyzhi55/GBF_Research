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
│       └── features.py                 # 共享：nearest_target_distance / compute_adf_features
├── configs/focus_operator.yaml         # ★ 算子机读定义（窗口/频带/特征组/d_alert/跨对象协议）
├── docs/
│   ├── focus_operator_spec.md          # 算子正式规范（1 页定义）
│   └── reproducibility_checklist.md    # 可复现材料清单（含待补项）
├── tests/                              # 活动测试：test_focus_{operator,freq,stats,mmd,separability} + features 等
├── outputs/focus30_n19/                # 结果产物（见 §7）
├── supplementary/                      # ◇ 被证伪的频域机制材料（保留、不进主线；见 §8）
├── mock/                               # 开发用模拟数据生成器（本地无真数据时冒烟测试）
├── legacy/                             # ▣ 归档的深度学习 track（冻结，不接入导入；见 §9）
├── requirements.txt                    # 活动依赖（legacy 的 torch/mamba 已注释）
├── README_GBF.md                       # 本文件
└── 实验报告_算子范式_跨对象专注指纹_20260929.md   # 当前结果报告（11 个实验，含数据表）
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

## 5. 实验目录（有效实验，按证据链归类）

对应导师四步框架（构建算子 → 可区分性+紧致性 → 验证+边界 → 跨数据集）与建议的 Results 顺序。

### A. 前提门槛（数据可信）
| 实验 | 脚本 | 证明 | 输出 |
|---|---|---|---|
| ① 状态操纵检验 | `focus30_state_manipulation.py` | 独立客观通道（PERCLOS/眨眼/长闭眼/虹膜遮蔽）验证低专注被诱导出；95% 通过 → n=19 合法 | `state_manipulation/` |
| ② 视频眼动估计效度 | `focus30_validity.py` | 有效帧占比、分半信度（σ/IQR/LF ≥0.90）→ 测量可重复 | `validity/` |

### B. 核心性质（可区分性 + 紧致性）
| 实验 | 脚本 | 证明 | 输出 |
|---|---|---|---|
| ③ 可区分性·特征消融+LOSO | `focus30_feature_ablation.py` | 时域 LOSO 83.7%、全特征 85.7%；谱形/d_alert_norm≈随机 | `ablation/` |
| ④ 特征紧致性 | `focus30_compactness.py` | Fisher/轮廓/LOSO落簇 + vs随机 p=0.001 | `compactness/` |
| ★ ⑤ MMD 指标对比 | `focus30_mmd.py` | 分布度量 intra(紧致)↓ / inter(可分)↑ / sep=inter÷intra，横向对比多表征：**偏差距离**(GBF 源信号,逐窗[mean,std])、GBF 核心 [σ,IQR]、时域、d_alert、谱形、**面部阴性对照**。实测 [σ,IQR] sep≈3.1(FG)/3.5(GAIPAT)、95–97% inter>intra、p<1e-4；面部对照 sep≈1（不可分）；谱形/d_alert_norm sep 最低且 FG 不显著 | `mmd/` |
| ⑥ 置换检验（方向修正） | `focus30_permutation.py` | σ/IQR/abs_TOTAL/d_alert_abs 组级 p=1e-4、19/19 同向 → 效应真实非时间伪迹 | `permutation/` |
| ★ ⑭ 联合分离性（置信椭圆） | `focus30_separability.py` | GBF 通道高/低专注 95% 置信椭圆分离（SR/椭圆重叠/置换 p）+ 并排**面部阴性对照**(pc1/pc2) → 通道特异性。两个特征轴由**代码顶部全局变量 `GBF_FEATURES` 指定**（不走命令行），默认同族 `[sigma, iqr]`；全部可选特征在代码内列出。FG 实测 GBF SR=1.39、重叠 49%、perm p=0.001（分离）；面部对照本地 mock 验证 SR≈0.03、重叠≈99%、NS（真数据需 `--data-root`） | `separability/` |

### C. 边界与替代解释排除
| 实验 | 脚本 | 证明 | 输出 |
|---|---|---|---|
| ⑦ 边界发现·逐样本 | `focus30_boundary.py` | 仅 04(θ反向)+13(操纵)失效；σ 零反向、LOSO 零错分；失效集中于"弱失稳+高基线波动"簇 | `boundary/` |
| ⑧ 头动/眨眼伪迹控制 | `focus30_artifact_control.py` | Δσ 与 Δ眨眼率≈无关；低眨眼半组 10/10 Δσ>0 → 非眨眼伪迹 | `artifact_control/` |
| ⑨ 非注视阴性对照 | `focus30_nongaze_control.py` | 仅 facial_landmark_35；hard≈随机、easy 弱趋势 → 通道特异性 | （单独运行）|
| ⑩ 身份混淆统计 | `focus30_identity_stats.py` | 被试内设计+混合模型+LOSO；身份混淆受控（不声称高度解耦） | （单独运行）|
| ⑪ 时间进程 | `focus30_timecourse.py` | σ 时间斜率 NS（非纯累积）；cv_within 下降 → 持续性抬升 | `timecourse/` |

### D. 增量特征 & 外部效度
| 实验 | 脚本 | 证明 | 输出 |
|---|---|---|---|
| ⑫ 眼动动态 | `focus30_gaze_dynamics.py` | 眼速 209→653 px/s（dz2.85），LOSO +8.4pp 增量；注视时长/切换率待调阈值重测 | `dynamics/` |
| ⑬ 跨数据集 GAIPAT | `focus30_cross_dataset.py` | 相同算子/超参，时域 LOSO 84.3%(半窗)→94.7%(全窗)；跨人群/任务/单位泛化 | `cross_dataset/` |

### E. 说明：旧版椭圆（已归档，未改动）
| 项 | 现状 |
|---|---|
| plan-v3 Gamma θ/k 联合椭圆 | 原 `verify_h1_h2_core.py` → `figures.py::fig3_confidence_ellipses` 用 Gamma θ/k 画椭圆，随频域材料留在 `supplementary/`、**内容零改动**；主线已由 ⑭（同族经验统计量 σ/IQR 版 + 面部阴性对照）取代。θ/k 与 σ/IQR 方法不同源，故不混轴（见 §4 方法学一致性说明） |

---

## 6. 运行方式

> **数据位置**：真实数据在远程 Linux 服务器；本地无真数据时可用 `mock/` 生成模拟数据做冒烟测试。

**前置**（服务器上，一次性）：
```bash
pip install -r requirements.txt
# 上游抽取：JSONL → gamma_params_table.csv + frame_deviations.npz
python scripts/extract_gamma_params.py --data-root <JSONL_ROOT> \
    --output-dir outputs/core_experiment/extraction --seed 42
```

**一键运行整条 GBF 管线**（门槛 → 算子 → 紧致性/消融 → 置换/效度 → 边界/跨数据集 → MMD → 联合分离性 → P1）：
```bash
bash scripts/focus30_operator_run_all.sh <JSONL_DATA_ROOT> <EYE_METRICS_CSV> <GAIPAT_ROOT> [OUT]
# 环境变量：RUN_EXTRACT=true 先跑抽取；SKIP_CROSS=true 跳过 GAIPAT；EXTRACT=... 抽取产物目录
```

**单独运行某个实验**（示例）：
```bash
python scripts/focus30_operator_build.py --results-dir outputs/core_experiment/extraction \
    --include-csv outputs/focus30_n19/state_manipulation/included_subjects.csv \
    --output-dir outputs/focus30_n19/operator
python scripts/focus30_mmd.py --data-root <FG_JSONL> --gaipat-root <GAIPAT_JSONL>
#   算子特征表征默认读 operator_features_n19.csv + gaipat_operator_features.csv；
#   --data-root/--gaipat-root 追加"偏差距离 + 面部阴性对照"表征（缺省则只跑算子表征）
python scripts/focus30_separability.py --data-root <FG_JSONL>
#   椭圆特征轴在脚本顶部全局变量 GBF_FEATURES 指定（默认 [sigma, iqr]，不走命令行）；
#   --data-root 提供面部阴性对照面板（缺省则只画 GBF 面板）
python scripts/focus30_compactness.py
```

**本地测试**（无需真数据）：
```bash
python mock/make_mock_fatigueguard.py --output-dir /tmp/mock_fg --n-subjects 6   # schema 一致的模拟 JSONL
python -m pytest tests/ -q                # 活动单元测试（含 test_focus_mmd / test_focus_separability）
```

---

## 7. 输出目录（`outputs/focus30_n19/`）

| 子目录 | 内容 |
|---|---|
| `state_manipulation/` | 各客观指标×条件统计、`included_subjects.csv`（n=19 门槛） |
| `operator/` | `operator_features_n19.csv` / `_n20.csv`（算子特征表，所有下游的输入） |
| `compactness/` | `compactness_metrics.csv`、`compactness_loso_per_subject.csv`、`compactness_summary.json` |
| `ablation/` | `feature_ablation_loso.csv`、`per_subject_loso.csv`、`feature_ablation_summary.json` |
| `mmd/` | ★ `mmd_per_subject.csv`、`mmd_summary.csv`、`mmd_summary.json`、`mmd_separability_bars.{png,pdf}`（偏差距离/GBF特征/面部对照多表征对比） |
| `separability/` | ★ `separability_metrics.csv`、`separability_summary.json`、`separability_ellipses.{png,pdf}`（GBF vs 面部阴性对照置信椭圆） |
| `permutation/` | `permutation_correct_direction.csv`、`permutation_summary.json` |
| `boundary/` | `per_subject_profile.csv`、`failure_cases.csv`、`failure_mode_clustering.csv`、`boundary_statement.md` |
| `cross_dataset/` | `gaipat_operator_features.csv`、`gaipat_loso.csv`、`gaipat_compactness.csv`、`cross_dataset_summary.json` |
| `dynamics/` `timecourse/` `artifact_control/` `validity/` | 对应 P1 实验产物 |

---

## 8. 补充材料 / 被证伪的频域机制（`supplementary/`）

导师 20261001 评估明确：原 H2″"频域重分配"（LF↓、MF↑、总功率不放大）**已被数据推翻**——低专注时**全频段同放大 ~3.1×**（整体退化），绝对 PSD∝方差；"归一化占比 LF↓"是恒等式陷阱。物理意义改写为：**低专注时注视偏差整体幅度放大、分布变宽、尾部变厚**，而非频域重分配。

保留为**证伪/补充材料**（可运行，同级目录，导入路径不变）：
- `focus30_frequency.py`、`focus30_self_anchor.py`：Welch 分段频域 + S4.12 自我锚定（结论：LF 无法解释被试间稳定性差异，Branch B）。
- `fft_fingerprint_analysis.py`：旧 FFT d_min 频域重分配分析。
- `verify_h1_h2_core.py`：plan-v3 H1/H2 Δ框架 + **联合分离性椭圆图**（`figures.py::fig3`，ADF θ/k vs 面部阴性对照）。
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

GBF 是一个从注视轨迹提取窗口级 σ/IQR/θ 特征的**跨对象专注算子**：在 FatigueGuard（n=19）上**可区分**（LOSO 84–86%）、**紧致**（Fisher/轮廓/MMD separability 显著优于随机）、**稳定**（置换 19/19、跨难度/K/窗长一致）、**边界很窄**（仅 04/13 失效），并在 GAIPAT（62 人，跨人群/任务/单位）**泛化成立**（时域 LOSO 94.7%）；核心特征为时域 σ/IQR/θ（+ 眼动速度增量），频域谱形与 d_alert_norm 无独立跨对象信息（原频域重分配假说已证伪）。
