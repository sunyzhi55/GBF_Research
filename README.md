# GBF · 跨对象专注行为指纹算子

> **Gaze Behavior Fingerprint（GBF）**：把 30 Hz 视频估计的注视轨迹映射为窗口级特征
> **x_W = [σ, IQR, θ]**（+ k 辅助）的**确定性算子**——无需个体专注基线、标注或再训练，
> 即可跨对象区分高 / 低专注。

本文件是**入口页**（怎么装、怎么跑、结果在哪）。方法、逐实验口径与判据见
[`README_GBF.md`](README_GBF.md)；产物目录地图与"哪些数字不能混用"见
[`outputs/README.md`](outputs/README.md)。

---

## 快速开始

```bash
pip install -r requirements.txt          # numpy/scipy/sklearn/pandas/matplotlib/pyyaml/tqdm/pytest

# 列出全部实验命令（23 个）
python scripts/gbf.py --list

# 整链复现（服务器；三个输入：JSONL 根、上游 eye-metrics 目录、GAIPAT 根）
bash scripts/run_all.sh <JSONL_ROOT> <EYE_METRICS_DIR> <GAIPAT_ROOT>

RUN_TF_SENSITIVITY=true nohup bash scripts/run_all.sh /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/hongmo_eye_metrics /bigdisk/shenxy/4080_2/Dataset/gaipat/20260723_GAIPAT > results_20261130.txt 2>&1 &

# 单个实验（参数与原 focus30_*.py 完全一致）
python scripts/gbf.py ablate --features outputs/operator/operator_features_n19.csv \
    --output-dir outputs/discriminability/main

# 单元测试
python -m pytest tests/ -q
```

无真实数据时可先跑通流程：

```bash
python mock/make_mock_fatigueguard.py --output-dir /tmp/mock_fg --n-subjects 6
```

---

## 仓库导航

| 位置 | 内容 |
|---|---|
| `scripts/gbf.py` | **唯一入口**：`python scripts/gbf.py <command>`（旧脚本名作别名仍可用） |
| `scripts/run_all.sh` | 一键流水线；产物路径由 `src/analysis/paths.py` 统一提供 |
| `src/analysis/` | 纯函数层：算子、评估严谨性、紧致性、MMD、分离性、闭眼、三通道… |
| `src/analysis/experiments/` | 23 个实验模块（一个实验一个文件，逻辑与旧脚本一致） |
| `configs/focus_operator.yaml` | 算子机读定义（v1.0 冻结：σ/IQR 核心、θ 支持、k 辅助） |
| `docs/` | 算子规格书、预注册修订、可复现清单 |
| `outputs/` | 结果产物（按证据链分组，**不进 git**；完整性由 `outputs/_baseline/` 钉住） |
| `tools/` | 研发工具：结构闸门、数值回归、产物迁移、清单生成 |
| `supplementary/` `legacy/` | 被证伪的频域材料 / 归档的深度 track（均不接入主线） |

---

## 结果在哪

产物分为 `extraction → gate → validity → claims → rigor → controls → boundary → sensitivity`
八组，逐目录说明与生成命令见 [`outputs/README.md`](outputs/README.md)。论文引用的核心数字：

| 量 | 值 | 产物 |
|---|---|---|
| FatigueGuard 可区分性（n=19，被试级宏平均） | 83.7% [80.1, 87.4]，AUC 0.937 | `discriminability/` |
| 方向一致性 | σ 19/19 同向，Δ+86.05 px，p=1e-4 | `discriminability/` |
| 紧致性 | σ Fisher 2.123、落簇 76.9%、被试级 p=0.001（k 例外 p=0.076 NS） | `discriminability/` |
| 联合分离性 | SR 3.70，椭圆重叠 15.8%，置换 p=0.001；面部对照 SR 0.21 全 NS | `separability/` |
| 跨数据集复现（GAIPAT 256/128） | 被试级宏平均 92.6%，池化 94.7% | `cross_dataset/w256_s128/` |
| 闭眼污染控制 | 仅睁眼帧重算 Δσ +59.1 px，17/17，p=7.6e-6 | `controls/` |
| 身份可解码性 | ID-Acc 11.4%（chance 5.3%） | `boundary/` |

> 这些数字被 `outputs/_baseline/HEADLINES.json` 钉住，重构后可用
> `python tools/regress.py check --root outputs` 校验是否被意外改动。

---

## 不变的约定

- **算子冻结**（v1.0）：σ、IQR 为核心，θ 支持，k 辅助；归一化谱形 / `d_alert_norm` / 各频段绝对功率
  **不属于算子输出**，仅作消融候选（证明无独立增量）。
- **样本口径**：主分析 n=19（13 号因独立操纵门槛剔除，仅附录）；n=20 全样本敏感性另报。
- **统计单元**：窗口是算子输出/描述单元，**跨被试推断一律以被试为单元**；LOSO 主准确率 = 被试级宏平均。
- **不声称**：因果机制、身份解耦、临床疲劳含义、分布外/人口级泛化、眼动仪级精度、频段重分配（已证伪）。

---

## 文档索引

| 文档 | 用途 |
|---|---|
| [`README_GBF.md`](README_GBF.md) | 方法流程、20 个实验的判据与产物对照、运行方式 |
| [`outputs/README.md`](outputs/README.md) | 产物地图 + 同名指标口径登记（SR/MMD/facial 两套口径不可混用） |
| [`docs/focus_operator_spec.md`](docs/focus_operator_spec.md) | 算子 v1.0 正式规格（冻结） |
| [`docs/preregistration_revision.md`](docs/preregistration_revision.md) | 预注册修订与术语统一（H2 证伪记录） |
| [`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md) | 可复现材料清单与数据可用性声明模板 |
