# scripts/ — 入口

```bash
python scripts/gbf.py --list
python scripts/gbf.py <command> [与旧脚本相同的 flags]
```

`gbf.py` 只做三件事：把 `src/` 放进 `sys.path`、把 `argv[1:]` 交给对应模块、把模块的
`sys.argv` 改写成它自己的命令行。因此每条命令的 **flag 名称、默认值、输出文件名都与重构前
完全一致**（可用 `python tools/verify_refactor.py cli` 复核）。

`run_all.sh` 是整链复现脚本：产物路径从 `src/analysis/paths.py` 读取，脚本内不写死任何
outputs 路径；任一阶段失败会记录并在末尾以非零码退出（`STRICT=true` 则立即中止）。

## 旧脚本名 → 新命令

迁移期的命令对照。旧名仍可作为**别名**传给 `gbf.py`（例如
`python scripts/gbf.py focus30_feature_ablation …` 等价于 `gbf.py ablate …`），
但 `scripts/focus30_*.py` 这些文件本身已经不存在。

| 旧脚本 | 新命令 | 作用 |
|---|---|---|
| `extract_gamma_params.py` | `extract` | JSONL → Gamma 表 + 逐帧偏差 |
| `focus30_operator_build.py` | `build` | 算子特征表（n19 + n20） |
| `focus30_state_manipulation.py` | `gate` | 状态操纵门槛 → `included_subjects.csv` |
| `focus30_validity.py` | `validity` | 测量效度 + 闭眼帧 confidence 核查 |
| `focus30_validframe_check.py` | `validframe` | 闭眼帧核查（只用已存 drift） |
| `focus30_feature_ablation.py` | `ablate` | 特征消融 + LOSO |
| `focus30_compactness.py` | `compactness` | 紧致性 + 被试级置换 |
| `focus30_permutation.py` | `permutation` | 被试内标签置换 |
| `focus30_separability.py` | `separability` | 被试级置信椭圆分离 |
| `focus30_mmd.py` | `mmd` | 分布层 MMD |
| `focus30_cross_dataset.py` | `cross` | GAIPAT 跨数据集（一个窗网格） |
| `focus30_eval_metrics.py` | `eval` | 协议核对/混淆矩阵/CI/窗长敏感性/合格线 |
| `focus30_nongaze_control.py` | `nongaze` | 面部外观阴性对照 |
| `focus30_channel_comparison.py` | `channels` | 三通道同口径对比 |
| `focus30_closure_sensitivity.py` | `closure` | 逐窗无闭眼敏感性 |
| `focus30_artifact_control.py` | `artifacts` | 眨眼/PERCLOS 伪迹控制 |
| `focus30_boundary.py` | `profile` | 逐样本失效画像 + 边界陈述 |
| `focus30_timecourse.py` | `timecourse` | 段内 σ 时间进程 |
| `focus30_gaze_dynamics.py` | `dynamics` | 眼动动态 + LOSO 增量 |
| `focus30_identity_stats.py` | `identity` | 身份混淆统计 |
| `focus30_identity_probe.py` | `identity-probe` | 身份可解码性 |
| `focus30_tf_asymmetry_sensitivity.py` | `tf` | TF 校准不对称敏感性 |
| `focus30_main_figures.py` | `figures` | 主图 fig1 / fig3 / fig4 |
| `focus30_operator_run_all.sh` | `run_all.sh` | 一键流水线 |

实现位置：`src/analysis/experiments/<模块>.py`（统计逻辑仍在 `src/analysis/*`，所以没有数据也能单测）。
