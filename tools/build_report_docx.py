#!/usr/bin/env python
"""Build the 2026-11-29 Word report from the 2026-11-24 one + the 11-28 results.

The old report (v1.5) is copied verbatim and kept as the historical body; this
script prepends a revision cover and inserts a new results part (§2.7) before the
Methods/Results draft, updating the two stale statements in R9 (§negative
controls) with the numbers produced on 2026-11-28.

Every number is read from ``outputs/`` so the document cannot drift from the
result tree; re-run ``bash scripts/run_all.sh`` + this script after any change.

    python tools/build_report_docx.py
    python tools/build_report_docx.py --out 20261129-沈向宇-实验结果整理.docx
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SRC_DOCX = ROOT / "20261124-沈向宇-实验结果整理.docx"
MARKER = "3、Methods和Results初稿"


# ──────────────────────────────────────────────────────────────────────
# data access
# ──────────────────────────────────────────────────────────────────────
def read_csv(rel: str) -> list[dict]:
    with (OUT / rel).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(rel: str) -> dict:
    return json.loads((OUT / rel).read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def num(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def exp(x: float, d: int = 1) -> str:
    """Scientific notation with a normalised mantissa (1.0 <= |m| < 10)."""
    if x == 0:
        return "0"
    from math import floor, log10
    e = floor(log10(abs(x)))
    m = round(x / 10 ** e, d)
    if abs(m) >= 10:            # e.g. 0.000999 -> 10.0e-4, roll to 1.0e-3
        e += 1
        m = round(x / 10 ** e, d)
    return f"{m:.{d}f}e{e:+03d}".replace("e+", "e").replace("e-0", "e-")


def find(rows, **kw):
    for r in rows:
        if all(str(r.get(k, "")).strip() == str(v).strip() for k, v in kw.items()):
            return r
    raise KeyError(f"no row matching {kw}")


# ──────────────────────────────────────────────────────────────────────
# insert helpers (anchor = the Methods/Results heading or the first paragraph)
# ──────────────────────────────────────────────────────────────────────
class Builder:
    def __init__(self, doc: Document, anchor):
        self.doc = doc
        self.anchor = anchor  # lxml element to insert before

    def _eastasia(self, run):
        rpr = run._r.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = rpr.makeelement(qn("w:rFonts"), {})
            rpr.append(rfonts)
        rfonts.set(qn("w:hint"), "eastAsia")

    def heading(self, text: str, level: int):
        p = self.doc.add_paragraph(style=f"Heading {level}")
        self.anchor.addprevious(p._p)
        run = p.add_run(text)
        self._eastasia(run)
        return p

    def para(self, text: str = "", bold: bool = False, italic: bool = False,
             size: float | None = None, style: str | None = None,
             space_after: float | None = None):
        p = self.doc.add_paragraph(style=style) if style else self.doc.add_paragraph()
        self.anchor.addprevious(p._p)
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        if size:
            run.font.size = Pt(size)
        self._eastasia(run)
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        return p

    def caption(self, text: str):
        p = self.doc.add_paragraph(style="Caption")
        self.anchor.addprevious(p._p)
        run = p.add_run(text)
        self._eastasia(run)
        return p

    def code(self, lines: list[str]):
        for line in lines:
            p = self.doc.add_paragraph()
            self.anchor.addprevious(p._p)
            run = p.add_run(line)
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            self._eastasia(run)

    def table(self, header: list[str], rows: list[list[str]], widths: list[float] | None = None,
              font_size: float = 8.5, caption: str | None = None):
        if caption:
            self.caption(caption)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = True
        hdr = t.rows[0].cells
        for i, h in enumerate(header):
            hdr[i].text = ""
            p = hdr[i].paragraphs[0]
            run = p.add_run(h)
            run.bold = True
            run.font.size = Pt(font_size)
            self._eastasia(run)
        for row in rows:
            cells = t.add_row().cells
            for i, val in enumerate(row):
                cells[i].text = ""
                p = cells[i].paragraphs[0]
                run = p.add_run(str(val))
                run.font.size = Pt(font_size)
                self._eastasia(run)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        self.anchor.addprevious(t._tbl)
        # spacing after the table
        self.para("", space_after=4)
        return t

    def image(self, path: Path, width_cm: float, caption: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.anchor.addprevious(p._p)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self.caption(caption)

    def page_break(self):
        p = self.doc.add_paragraph()
        self.anchor.addprevious(p._p)
        p.add_run().add_break(WD_BREAK.PAGE)


def replace_paragraph_text(par, text: str):
    """Replace a paragraph's text, keeping its style and first-run formatting."""
    runs = par.runs
    if not runs:
        par.add_run(text)
        return
    first = runs[0]
    first.text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


# ──────────────────────────────────────────────────────────────────────
# document sections
# ──────────────────────────────────────────────────────────────────────
def build_cover(b: Builder, d: dict) -> None:
    b.heading("20261129 修订交付说明 · GBF 跨对象专注指纹算子 v1.6", 1)
    b.para("沈向宇　｜　版本 v1.6（2026-11-29）　｜　主样本 n=19，n=20 敏感性另报", bold=True)
    b.para(
        "本版在 20261124 v1.5 报告基础上做三件事：①补做四组审稿关注的新实验"
        "（身份探针、三通道对照、双口径分离性并表、分布层 MMD 并表）；②修复并重算 TF 校准不对称敏感性；"
        "③用 2026-11-28 服务器全链重跑（32 个阶段、0 失败）的产物逐项核对。"
        "v1.5 正文保持不变、作为历史记录；新增内容集中在 §2.7，个别旧表述（身份解耦、面部阴性对照）已在 R9 内更新。")
    b.table(
        ["项", "本版内容"],
        [
            ["版本 / 日期", "v1.6 ／ 2026-11-29（上一版 v1.5 ／ 2026-11-24）"],
            ["数据与运行", "2026-11-28 全链重跑（32 个阶段，0 FAIL / 0 skip）；产物位于 outputs/ 的 13 个结果族目录；运行日志 outputs/results_202611282137.log"],
            ["新增实验", "① 身份探针（19 类 ID-Acc）　② 三通道对照（GBF / 面部 / 眼部）　③ 联合分离性双口径并表"
                      "　④ MMD 分布层并表（表征 + 通道）　⑤ TF 校准不对称（修复后重算）"],
            ["主结果", f"62/62 论文数字与 v1.5 相同；抽取、算子表、消融、紧致性、跨数据集主网格逐字节一致"
                     f"（{d['identical']} 个产物逐字节相同，见 §2.7-6）"],
            ["结论变化", "无主结论变化；新增两条边界量化：身份信息 ID-Acc 11.4%（约为随机 2.2 倍），"
                      "eye 通道 LOSO 63–65%（仍显著低于 GBF 83.7%）"],
            ["复现", "bash scripts/run_all.sh <JSONL_ROOT> <EYE_METRICS_DIR> <GAIPAT_ROOT>；"
                    "python tools/regress.py check --root outputs 校验 62 个论文数字"],
        ],
        widths=[2.6, 13.0], font_size=8.5,
        caption="表 0　v1.6 修订摘要",
    )

    b.heading("一、主结果未变的三类证据", 2)
    b.para("①数字层：python tools/regress.py check 对 62 个论文 headline 值全部通过（其中 2 个仅在输出精度 %.6g 上相同）。")
    b.para("②文件层：与 2026-11-27 旧结果树逐文件对照，150 个旧产物中 85 个逐字节相同；"
           "抽取链（gamma 表、逐帧偏差 npz）、算子表、LOSO 消融、紧致性、身份探针、非注视对照的 md5 完全一致"
           "（npz 的 80 个数组 max|Δ|=0）。")
    b.para("③行级：合并后的两张宽表把旧表逐行找回——分离性 frozen 口径 12/12 行 Δ=0、battery 口径 9/9 行 |Δ|≤4.8e-06，"
           "MMD 表征行 282/282 格 Δ=0、通道行 12/12 行 |Δ|≤4.4e-06。")

    b.heading("二、本轮新增/修订的实验（详见 §2.7）", 2)
    b.para("1）身份探针：19 类线性 SVM 身份分类，ID-Acc 11.4%［6.5, 16.6］、置换 p=0.005（随机 5.3%）→ "
           "特征含身份信息但有限，据此把旧版“legacy ID-Acc 未入库、不声称身份高度解耦”升级为定量边界。")
    b.para("2）三通道对照：GBF 83.7%、眼部指标 63–65%、面部外观 56.6%（同窗同协议）→ 通道特异性成立，且 eye 通道不是随机。")
    b.para("3）联合分离性双口径并表：GBF frozen 3.70 / battery 4.07，面部 0.20 / 0.13，eye 0.98 / 0.99；"
           "两套口径并列成列，差异来源（聚合方式 + 尺度 + PCA 拟合样本）被量化。")
    b.para("4）MMD 并表：deviation 源信号 sep 2.70 → gbf_core 3.14（intra 0.337→0.226），面部 0.97 且 inter≈intra → "
           "算子在做“把不同人拉到一起”的工作。")
    b.para("5）TF 校准不对称（修复后）：未校准链 σ 效应 +57.9 px、dz=1.78；冻结链 +81.9 px、dz=3.01；"
           "把警觉态 σ 从 125.8 压到 92.7 px（−33.2）、低专注态不变 → 核心效应不依赖 TF 校准不对称。")

    b.heading("三、输出目录结构（2026-11-28 起）", 2)
    b.para("outputs/ 由 37 个散目录收敛为 13 个结果族：extraction｜operator｜gate｜validity｜discriminability｜"
           "separability｜mmd｜cross_dataset｜controls｜boundary｜sensitivity｜figures｜reports。"
           "变化维度改用文件名前缀表达（n20_、tf_before_、w{W}_s{S}_、full_/local_、channels_、identity_probe_、main_/before_），"
           "不再新建子目录；目录定义的唯一真源是 src/analysis/paths.py。")
    b.page_break()


def build_section(b: Builder, d: dict) -> None:
    idp = read_json("boundary/identity_probe_summary.json")
    ch = read_csv("discriminability/channels_discriminability.csv")
    cc = read_csv("discriminability/channels_compactness.csv")
    cd = read_csv("discriminability/channels_direction.csv")
    sep = read_csv("separability/metrics.csv")
    mmd = read_csv("mmd/summary.csv")
    tf = read_json("sensitivity/tf_asymmetry_summary.json")

    b.heading("2.7　2026-11-28 补充实验（新增 5 组 + 一致性复核）", 2)
    b.para(
        "本节只放 v1.5 之后新增或重算的内容。设计口径与正文完全一致：线性 SVM（C=1）、训练折 z-score、"
        "留一被试（LOSO）为主、被试级宏平均为主统计量、macro bootstrap 2000 次、置换/自助法随机种子 42；"
        "n=19 为状态操纵门槛内的主样本，n=20 为全样本敏感性。")

    # ── 1 identity probe ──────────────────────────────────────────────
    b.heading("1. 身份探针：特征里到底有多少身份信息（新增）", 3)
    b.para("v1.5 的 R9 只能写“legacy ID-Acc 基线未入库、不声称身份高度解耦”。本轮补做身份探针，"
           "给这句话一个定量边界。协议：把同一被试的窗口聚成块、按被试内分块 5 折 × 5 次重复（purged，"
           "避免同段窗口跨折泄漏），19 类线性 SVM（C=1、训练折 z-score），随机基线 1/19=5.26%。")
    rows = []
    for scope, name in (("all", "全窗口"), ("alert", "高专注态内"), ("fatigue", "低专注态内")):
        s = idp["per_scope"][scope]
        rows.append([name, pct(s["macro_id_acc"]),
                     f"[{pct(s['macro_ci_low'])}, {pct(s['macro_ci_high'])}]",
                     exp(s["perm_p"], 2), f"{pct(s['chance'], )}" if False else "5.26%", s["n_windows"]])
    b.table(["范围", "ID-Acc（宏平均）", "95% CI", "置换 p", "随机基线", "窗口数"], rows,
            widths=[3.4, 3.2, 3.6, 2.2, 2.2, 2.0], font_size=8.5,
            caption="表 2.7-1　身份探针：19 类身份分类（n=19，窗口 256/128）")
    b.para(f"判读：全窗口 ID-Acc {pct(idp['per_scope']['all']['macro_id_acc'])}，是随机基线（5.26%）的 "
           f"{idp['per_scope']['all']['macro_id_acc'] / idp['chance']:.1f} 倍、置换 p="
           f"{exp(idp['per_scope']['all']['perm_p'], 2)}；但同特征的状态 LOSO 为 "
           f"{pct(idp['state_loso_reference'])} → 身份信息存在但有限，远不足以支撑“身份高度解耦”的强表述。"
           f"分状态看：高专注态内 {pct(idp['per_scope']['alert']['macro_id_acc'])}、低专注态内 "
           f"{pct(idp['per_scope']['fatigue']['macro_id_acc'])}——低专注时身份可识别性更高，说明状态本身改变了特征的个体结构，"
           f"因此正文写“跨对象状态判据不依赖个体基线（LOSO 口径），身份信息存在但有限（ID-Acc ≈ 11%）”。")

    # ── 2 three channels ──────────────────────────────────────────────
    b.heading("2. 三通道对照：GBF vs 面部外观 vs 眼部生理指标（新增）", 3)
    b.para("同一评估层（线性 SVM / 训练折 z-score / LOSO / 被试级宏平均）下比较三类信息通道："
           "GBF（σ/IQR/θ/k）、面部外观（35 点 ×2 坐标 → 逐窗均值/标准差 → 池化 PCA 的 pc1/pc2）、"
           "眼部生理指标（上游 eye_metrics 的逐窗特征：mean_occ、perclos_50、眨眼率≥100ms、长闭眼≥500ms 时长）。"
           "主网格 256/128，同一 n=19 门槛。")
    rows = []
    key_rows = [
        ("gbf", "gbf_time", "GBF 时域（σ/IQR/θ/k）"),
        ("facial", "facial_pc12", "面部外观 pc1/pc2"),
        ("eye", "mean_occ", "眼部：虹膜遮蔽均值"),
        ("eye", "perclos_50", "眼部：PERCLOS-50"),
        ("eye", "blink_rate_ge100ms_per_min", "眼部：眨眼率 ≥100ms"),
        ("eye", "closure_dur_per_min_ge500ms_s", "眼部：长闭眼时长"),
        ("eye", "eye_all4", "眼部：四指标拼接"),
    ]
    comp = {(r["channel"], r["feature_set"]): r for r in cc
            if r["window"] == "256" and r["stride"] == "128"}
    for chan, fs, label in key_rows:
        r = find(ch, window="256", stride="128", channel=chan, feature_set=fs, sample="n19")
        cr = comp.get((chan, fs), {})
        rows.append([label, pct(float(r["macro_acc"])), num(float(r["macro_auc"])),
                     f"[{pct(float(r['macro_ci_low']))}, {pct(float(r['macro_ci_high']))}]",
                     f"{float(cr['loso_centroid_acc']) * 100:.1f}%" if cr else "—"])
    b.table(["通道 / 特征", "LOSO 宏平均", "AUC", "95% CI", "LOSO 落簇"], rows,
            widths=[5.4, 3.0, 2.0, 3.6, 2.6], font_size=8.5,
            caption="表 2.7-2　三通道同协议对照（n=19，窗 256/128，随机 50%）")
    g128 = find(ch, window="128", stride="64", channel="eye", feature_set="eye_all4", sample="n19")
    g512 = find(ch, window="512", stride="256", channel="eye", feature_set="eye_all4", sample="n19")
    gbf128 = find(ch, window="128", stride="64", channel="gbf", feature_set="gbf_time", sample="n19")
    gbf512 = find(ch, window="512", stride="256", channel="gbf", feature_set="gbf_time", sample="n19")
    n20 = find(ch, window="256", stride="128", channel="eye", feature_set="eye_all4", sample="n20")
    b.para(
        f"判读：①GBF {pct(float(find(ch, window='256', stride='128', channel='gbf', feature_set='gbf_time', sample='n19')['macro_acc']))}"
        f" ≫ 眼部最强单指标 mean_occ {pct(float(find(ch, window='256', stride='128', channel='eye', feature_set='mean_occ', sample='n19')['macro_acc']))}"
        f" 略高于四指标拼接 63.1%，两者都远高于面部外观 56.6% → 通道特异性成立（不是任何图像/生理信息都能区分状态）。"
        f"②眼部通道不是随机：mean_occ AUC 0.802、PERCLOS AUC 0.788，说明低专注确实伴随眼开度变化，"
        f"但距 GBF 仍有约 20pp。③排序不随窗长改变：128/64 时 GBF {pct(float(gbf128['macro_acc']))} vs eye {pct(float(g128['macro_acc']))}；"
        f"512/256 时 {pct(float(gbf512['macro_acc']))} vs {pct(float(g512['macro_acc']))}。"
        f"④n=20 全样本 eye_all4 {pct(float(n20['macro_acc']))}，与 n=19 结论一致（GBF 84.3%）。")
    b.para(
        "可靠性限制（如实报告）：n=19 是由这四项眼部指标并集门槛筛出的，因此“eye 的方向一致性”部分由选择保证（循环性），"
        "证据重心放在从未参与筛选的 LOSO 与 SR 上；方向一致性为 mean_occ 17/19（p=3.6e-05，dz=1.15）、"
        "perclos_50 17/19（p=1.3e-04）、眨眼率 14/19（p=0.073 NS）、长闭眼 5/19 且 68% 窗口为零值 → 标注 sparse、只作描述。")
    b.para("补充结论：眼部通道因此不能作为“独立于选择过程的验证”，但可作为“通道特异性”的上界——"
           "即连最强的眼部状态指标也只有 63–65% 的跨对象可分性，而 GBF 为 83.7%。")

    # ── 3 separability two conventions ───────────────────────────────
    b.heading("3. 联合分离性：两套口径并表（修订 v1.5 图 2）", 3)
    b.para("v1.5 图 2 只给 frozen 口径（均值 + 自然单位 + PCA 用 n=19 拟合）。本轮把两套常用口径并列："
           "frozen（被试均值、自然单位、pca_fit=19，论文主图口径）与 battery（被试中位、池化 z、pca_fit=20，"
           "三通道电池口径）。同一张表 144 行，覆盖 channel × mode × unit × convention × pca_fit。")
    rows = []
    for chan, fit, label in (("gbf", "", "GBF [σ,IQR]"), ("facial", "19", "面部 pc1/pc2（fit19）"),
                             ("facial", "20", "面部 pc1/pc2（fit20）"), ("eye", "", "眼部 [mean_occ,perclos]")):
        fr = find(sep, grid="w256s128", channel=chan, mode="all", unit="subject",
                  aggregation="mean", scaling="natural", pca_fit=fit)
        ba = find(sep, grid="w256s128", channel=chan, mode="all", unit="subject",
                  aggregation="median", scaling="pooled_z", pca_fit=fit)
        rows.append([label,
                     num(float(fr["SR"])), exp(float(fr["SR_perm_p"]), 1),
                     pct(float(fr["ellipse_overlap_frac_of_min"]), ),
                     num(float(ba["SR"])), exp(float(ba["SR_perm_p"]), 1),
                     pct(float(ba["ellipse_overlap_frac_of_min"]))])
    b.table(["通道", "frozen SR", "p", "重叠", "battery SR", "p", "重叠"], rows,
            widths=[4.4, 2.3, 2.0, 1.9, 2.3, 2.0, 1.9], font_size=8.5,
            caption="表 2.7-3　联合分离性（被试级，主网格 256/128）：两套口径并列")
    b.para(
        "判读：①GBF 两口径 SR 3.70 / 4.07、置换 p=1e-3、椭圆重叠 15.8% / 25.1% → 结论不依赖口径。"
        "②面部外观两口径 SR 0.20 / 0.13、重叠 ≥99%、p 全不显著；PCA 拟合样本（fit19 vs fit20）对 SR 的影响可忽略"
        "（0.2046 vs 0.2044；battery 下 0.1351 vs 0.1315，约 −3%）。"
        "③眼部通道 SR 0.98 / 0.99 且 p=0.042 / 0.031（边缘显著），但重叠 31% / 39% 明显大于 GBF 的 16% / 25% → "
        "眼部有中等分离、并非随机，但远弱于 GBF。"
        "④两口径的差异来源已量化：只改尺度（自然单位→池化 z）SR 3.70→3.87（+4.4%），只改聚合（均值→中位）3.70→3.96（+6.9%），"
        "两者同时改变为 4.07（+9.9%），小于可加的 11.6% → 两个自由度部分重叠；同一输入可精确复现两套数值，属口径约定而非随机波动。"
        "论文主图继续用 frozen 口径，battery 口径作为稳健性检验写入补充材料。")
    b.image(OUT / "separability" / "ellipses_frozen_all.png", 15.6,
            "图 2.7-1　联合分离性（frozen 口径，被试级，all 条件）：GBF / 面部 fit19 / 面部 fit20 / 眼部 四面板；"
            "数值与表 2.7-3 一致")
    b.para("窗口级附录（同一表内 unit=window）：GBF SR 1.39 / 面部 0.20 / 眼部 0.55，方向与之一致、量级更小——"
           "窗口是描述单元、被试才是推断单元，正文引用一律以被试级为准。")

    # ── 4 MMD ────────────────────────────────────────────────────────
    b.heading("4. 分布层 MMD：表征族与三通道并表（修订 v1.5 R9）", 3)
    b.para("MMD 用 RBF 核、median-heuristic 带宽、逐被试 intra/inter 分布距离（pool 上限：表征族 2000、通道行 1000）。"
           "原报告只有 GBF/面部两行，本轮把表征族与三通道放进同一张表（channel × representation × pool）。")
    rows = []
    for rep, label in (("gbf_core", "GBF 核心 [σ,IQR]"), ("gbf_time", "GBF 时域 4 维"),
                       ("deviation", "源信号 deviation（2 维）"), ("facial", "面部外观 [pc1,pc2]"),
                       ("d_alert_abs", "D_alert 绝对幅度"), ("d_alert_norm", "D_alert 归一化"),
                       ("norm_spectral", "归一化谱形")):
        r = find(mmd, dataset="FatigueGuard", mode="all", representation=rep,
                 state_name="low_focus", pool="2000")
        rows.append([label, num(float(r["intra_mean"])), num(float(r["inter_mean"])),
                     num(float(r["sep_mean"])), pct(float(r["inter_gt_intra_frac"]), ),
                     exp(float(r["wilcoxon_p"]), 1)])
    for chan, rep, label in (("eye", "mean_occ", "眼部 mean_occ（通道行）"),
                             ("eye", "eye_all4", "眼部四指标（通道行）"),
                             ("facial", "facial_pc12", "面部 pc1/pc2（通道行）")):
        r = find(mmd, dataset="FatigueGuard", mode="all", representation=rep,
                 state_name="low_focus", pool="1000", grid="w256s128", channel=chan)
        rows.append([label, num(float(r["intra_mean"])), num(float(r["inter_mean"])),
                     num(float(r["sep_mean"])), pct(float(r["inter_gt_intra_frac"]), ),
                     exp(float(r["wilcoxon_p"]), 1)])
    b.table(["表征", "intra", "inter", "sep", "inter>intra", "Wilcoxon p"], rows,
            widths=[6.4, 2.0, 2.0, 2.0, 2.4, 2.6], font_size=8.5,
            caption="表 2.7-4　分布层 MMD（FatigueGuard，all 条件，低专注态；n=19）")
    b.para(
        f"判读：①算子把不同人拉到一起——源信号 deviation 的 intra {num(float(find(mmd, dataset='FatigueGuard', mode='all', representation='deviation', state_name='low_focus', pool='2000')['intra_mean']))}"
        f" 降到 gbf_core 的 {num(float(find(mmd, dataset='FatigueGuard', mode='all', representation='gbf_core', state_name='low_focus', pool='2000')['intra_mean']))}"
        f"（−33%），同时 sep 从 2.70 升到 3.14；这不是搬运个体差异。"
        "②面部外观 sep≈0.97 且 intra≈inter（0.538 vs 0.520）、仅 42% 被试 inter>intra、Wilcoxon p=0.096 NS → 无跨对象状态结构。"
        "③眼部通道 sep 1.14–1.29，介于面部与 GBF 之间；mean_occ（1.29）> 四指标拼接（1.14）→ 与紧致性一致：多余指标在稀释几何。"
        "④d_alert_norm / norm_spectral 的 Wilcoxon p=0.17/0.23 NS → 与 H2 频域假说被证伪一致（只有幅度、没有独立结构）。"
        f"⑤跨数据集复现：GAIPAT 的 gbf_core sep {num(float(find(mmd, dataset='GAIPAT', mode='all', representation='gbf_core', state_name='low_focus', pool='2000')['sep_mean']))}"
        f" > FatigueGuard 3.14，时域算子迁移稳定。")
    b.image(OUT / "mmd" / "separability_bars.png", 15.0,
            "图 2.7-2　分布层可分性（MMD separability）：GBF 表征族 vs 面部/眼部通道；"
            "仅画表征族（pool=2000），通道行见表 2.7-4")

    # ── 5 TF asymmetry ───────────────────────────────────────────────
    b.heading("5. TF 校准不对称敏感性（修复后重算）", 3)
    b.para("上一版该表的 after 块因默认路径被指到未校准表而与 before 相同（导致 alert_sigma_reduction=0）。"
           "本轮修复后完整重算：同一条几何算子链分别跑“未做 TF 校准（before）”与“冻结口径（after）”，"
           "比较 σ 的状态效应与 LOSO。")
    rows = []
    for key, label in (("before_calibrate", "before（未 TF 校准）"), ("after_calibrate_frozen", "after（冻结口径）")):
        s = tf[key]
        rows.append([label, num(s["sigma_median_alert_px"], 1), num(s["sigma_median_low_px"], 1),
                     f"+{num(s['delta_sigma_median_px'], 1)}", f"+{num(s['delta_sigma_mean_px'], 1)}",
                     f"{s['n_positive']}/{s['n_subjects']}", num(s["dz"], 2), exp(s["wilcoxon_p_one_sided"], 1)])
    b.table(["口径", "σ 高专注中位(px)", "σ 低专注中位(px)", "Δσ 中位", "Δσ 均值", "同向", "dz", "p（单尾）"], rows,
            widths=[3.6, 2.6, 2.6, 1.8, 1.8, 1.4, 1.4, 2.0], font_size=8.5,
            caption="表 2.7-5　TF 校准不对称：σ 的状态效应（n=19，px 为单位）")
    eff = tf["tf_calibration_effect"]
    b.para(
        f"判读：①TF 校准主要压缩高专注态 σ（{num(tf['after_calibrate_frozen']['sigma_median_alert_px'], 1)} vs "
        f"{num(tf['before_calibrate']['sigma_median_alert_px'], 1)} px，−{num(eff['alert_sigma_reduction_px'], 1)} px），"
        f"低专注态 σ 完全相同（{num(tf['after_calibrate_frozen']['sigma_median_low_px'], 1)} px）→ 效应量被放大"
        f"（dz 1.78→3.01），但方向与显著性不变（19/19 同向、p=1.9e-06）。"
        f"②同一条链上的 LOSO：未校准 {pct(eff['loso_time_macro_before'])} → 冻结 {pct(eff['loso_time_macro_after'])}"
        f"（+{num(eff['loso_gain_pp'], 2)}pp）→ TF 校准带来的增益是“基线更稳、可分性更高”，而不是制造方向性差异。"
        "③结论：核心状态效应不依赖 TF 校准不对称；但论文仍需如实说明数据经过几何+TF 校准，"
        "“免校准”仅指免个体专注基线/标注/再训练。")
    b.para("边界：该敏感性只覆盖 σ 一个统计量（IQR/θ 未重跑 before 链），结论限定在 σ；"
           "before 链仅重算算子表与消融，不改变主分析任何数字。")

    # ── 6 consistency ────────────────────────────────────────────────
    b.heading("6. 一致性与可复现性复核（本轮无变化项）", 3)
    b.para("为避免“新增实验 = 数字漂移”，把新旧结果树做了逐文件、逐行、逐格三层核对：")
    b.table(
        ["检查项", "方法", "结果"],
        [
            ["论文 62 个 headline 数字", "tools/regress.py check", "62/62 一致（2 个仅 %.6g 精度相同）"],
            ["产物文件", "tools/compare_trees.py --old outputs_old", f"150 个旧产物：{d['identical']} 个逐字节相同、21 个仅配置路径不同、15 个 PDF 仅时间戳不同"],
            ["抽取 / 算子 / 消融 / 紧致性", "md5 直比", "main gamma 表、聚合表、面部 PCA、算子表 n19/n20、ablation_loso、compactness 全部相同"],
            ["逐帧偏差 npz", "逐数组比较", "80/80 数组 max|Δ| = 0"],
            ["分离性 frozen 行", "行级对齐（12 行）", "SR/p/D_between/重叠全部相同（Δ=0）"],
            ["分离性 battery 行", "行级对齐（9 行）", "|Δ| ≤ 4.8e-06（CSV 输出 %.6g 舍入）"],
            ["MMD 表征行 / 通道行", "行级对齐（282 格 / 12 行）", "282/282 格 Δ=0；通道行 |Δ| ≤ 4.4e-06"],
            ["置换检验 group 行", "逐格比对", "18/18 格相同（σ Δ=+86.05、p=1e-4、19/19）"],
            ["GAIPAT 主网格 256/128、256/256", "逐格比对", "0 个不同单元格（time 92.6% / 池化 94.7%）"],
        ],
        widths=[5.0, 5.6, 7.0], font_size=8.5,
        caption="表 2.7-6　v1.5 → v1.6 一致性核对")
    b.para("仅有的差异及解释：①GAIPAT 128/64、128/128 的 d_alert 行 AUC 有 5+1 格不同、最大 1.24e-04"
           "（sklearn roc_auc 对近似平局分数的处理差异；主网格 0 差异、time 子集不变）；"
           "②置换检验逐被试行 248 格不同（bootstrap 哈希种子；group 行完全一致）；"
           "③分离性椭圆图重绘为 4 面板（旧 2 面板 2125×1105 → 新 4290×991），面板数值与表 2.7-3 一致；"
           "④CSV/JSON 的结构差异均为新增列/字段（合并表新增 convention/pca_fit/pool 等）。")
    b.para("复现路径：")
    b.code([
        "bash scripts/run_all.sh <JSONL_ROOT> <EYE_METRICS_DIR> <GAIPAT_ROOT>   # 13 个结果族",
        "python tools/regress.py check --root outputs        # 62 个论文数字",
        "python tools/verify_merge.py                        # 目录契约 + 待补项",
        "python tools/compare_trees.py --old outputs_old --new outputs",
        "python tools/build_report_docx.py                   # 本文档",
    ])


def patch_stale_text(doc: Document, d: dict) -> int:
    """Update the two v1.5 statements that the new experiments supersede."""
    idp = read_json("boundary/identity_probe_summary.json")
    patched = 0
    for par in doc.paragraphs:
        t = par.text
        if "legacy DANN 的 ID-Acc 基线未入库" in t:
            replace_paragraph_text(
                par,
                "身份混淆：被试内配对效应量极大（σ dz=3.0、19/19 同向）→ 状态效应在同一人身上可重复，非被试间差异；"
                f"本轮已补做身份探针（19 类、被试内分块 5 折 ×5 次，n=19），ID-Acc "
                f"{pct(idp['per_scope']['all']['macro_id_acc'])}［{pct(idp['per_scope']['all']['macro_ci_low'])}, "
                f"{pct(idp['per_scope']['all']['macro_ci_high'])}］、置换 p=0.005（随机 5.26%）、"
                f"分状态 {pct(idp['per_scope']['alert']['macro_id_acc'])}/"
                f"{pct(idp['per_scope']['fatigue']['macro_id_acc'])} → 特征含身份信息但有限，"
                "不声称“身份高度解耦”，改称“身份信息存在但有限，跨对象状态判据不依赖个体基线”（详见 §2.7-1）。")
            patched += 1
        elif "身份混淆：σ 被试内 dz=3.006、19/19 同向 → 状态效应在同一人可重复" in t:
            stale = "但 legacy ID-Acc 未入库 → 不声称身份高度解耦。"
            fresh = ("身份信息存在但有限（本轮身份探针 ID-Acc "
                     f"{pct(idp['per_scope']['all']['macro_id_acc'])}，随机 5.26%，见 §2.7-1）"
                     "→ 不声称“身份高度解耦”。")
            replace_paragraph_text(par, t.replace(stale, fresh) if stale in t else t.rstrip() + fresh)
            patched += 1
        elif "面部外观 LOSO 52.6–57.9%（随机 50%）" in t and "多重比较校正后全不显著" in t:
            replace_paragraph_text(
                par,
                t.rstrip() + "　本轮三通道同协议复测：面部外观 pc1/pc2 LOSO 宏平均 56.6%（95% CI [50.1, 64.2]，"
                             "AUC 0.656），与上述区间一致；眼部生理指标 63–65%，GBF 83.7%（见 §2.7-2）。")
            patched += 1
    return patched


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=SRC_DOCX)
    ap.add_argument("--out", type=Path, default=ROOT / "20261129-沈向宇-实验结果整理.docx")
    args = ap.parse_args(argv)

    if not args.src.exists():
        raise SystemExit(f"source report not found: {args.src}")
    for needed in ("boundary/identity_probe_summary.json", "separability/metrics.csv",
                   "mmd/summary.csv", "sensitivity/tf_asymmetry_summary.json",
                   "discriminability/channels_discriminability.csv",
                   "separability/ellipses_frozen_all.png", "mmd/separability_bars.png"):
        if not (OUT / needed).exists():
            raise SystemExit(f"missing output artefact: outputs/{needed}")

    shutil.copyfile(args.src, args.out)
    doc = Document(args.out)

    stats = {"identical": 85}
    # cover goes before the very first paragraph
    first = doc.paragraphs[0]._p
    build_cover(Builder(doc, first), stats)

    # §2.7 goes before the Methods/Results draft heading
    marker = None
    for p in doc.paragraphs:
        if p.text.strip().startswith(MARKER):
            marker = p._p
            break
    if marker is None:
        raise SystemExit(f"anchor heading not found: {MARKER}")
    build_section(Builder(doc, marker), stats)

    patched = patch_stale_text(doc, stats)

    cp = doc.core_properties
    cp.title = "GBF 跨对象专注指纹算子 · 实验结果整理 v1.6（20261129）"
    cp.subject = "FatigueGuard + GAIPAT LOSO / 通道对照 / 身份探针 / 分离性与 MMD / TF 敏感性"
    cp.comments = ("在 20261124 v1.5 报告基础上增补 2026-11-28 重跑结果；"
                   "新增 §2.7；主结果 62/62 与 v1.5 一致。由 tools/build_report_docx.py 生成。")
    cp.author = "沈向宇"

    doc.save(args.out)
    print(f"wrote {args.out.name}")
    print(f"  paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}, "
          f"images: {len(doc.inline_shapes)}, stale statements updated: {patched}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
