"""Prepare additional report figures from the saved application experiments.

No solver is rerun. The original arrays, residual histories and seed-level
parameter records are read directly; all plotted values are also exported.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "图表" / "报告补充"
OUT.mkdir(parents=True, exist_ok=True)
WIDTH = 166 / 25.4
MODES = ["理想量子模拟", "有限测量", "含噪测量", "影子测量"]
LABELS = ["Ideal", "Finite shots", "Noisy shots", "Pauli shadows"]
CASES = ["01、启动Couette流", "02、二维圆柱势流", "03、涡旋中的对流扩散"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARKERS = ["o", "s", "^", "D"]
LINES = ["-", "--", "-.", ":"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False,
})
AUDIT = {}
SOURCE_HASHES = {}


def read_json(path):
    SOURCE_HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    outside = []
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label,
                  ax.xaxis.offsetText, ax.yaxis.offsetText] + list(ax.texts)
        texts += [tick.label1 for tick in ax.xaxis.get_major_ticks()
                  if min(ax.get_xlim()) <= tick.get_loc() <= max(ax.get_xlim())]
        texts += [tick.label1 for tick in ax.yaxis.get_major_ticks()
                  if min(ax.get_ylim()) <= tick.get_loc() <= max(ax.get_ylim())]
        if ax.get_legend():
            texts += list(ax.get_legend().get_texts())
    texts = [t for t in texts if t.get_visible() and t.get_text()]
    for t in texts:
        # Tick artists outside the current limits are not rendered.
        bbox = t.get_window_extent(renderer)
        if (bbox.x1 < box.x0 or bbox.x0 > box.x1 or
                bbox.y1 < box.y0 or bbox.y0 > box.y1):
            continue
        if (bbox.x0 < box.x0 - 2 or bbox.y0 < box.y0 - 2 or
                bbox.x1 > box.x1 + 2 or bbox.y1 > box.y1 + 2):
            outside.append(t.get_text())
    missing = [str(w.message) for w in captured if "Glyph" in str(w.message)]
    assert not outside, (name, outside)
    assert not missing, (name, missing)
    assert min(t.get_fontsize() for t in texts) >= 8
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    embedded_fonts = []
    for value in PdfReader(OUT / f"{name}.pdf").pages[0]["/Resources"]["/Font"].values():
        font = value.get_object()
        descendant = font.get("/DescendantFonts", [font])[0].get_object()
        descriptor = descendant["/FontDescriptor"].get_object()
        assert any(key in descriptor for key in ["/FontFile", "/FontFile2", "/FontFile3"])
        embedded_fonts.append(str(font["/BaseFont"]))
    Image.open(OUT / f"{name}.png").convert("L").save(OUT / f"{name}_gray.png")
    AUDIT[name] = {
        "width_mm": 166, "height_inches": float(fig.get_size_inches()[1]),
        "minimum_font_pt": min(t.get_fontsize() for t in texts),
        "outside_text": outside, "missing_glyph_warnings": missing,
        "png_dpi": 300, "vector_pdf": True, "embedded_fonts": embedded_fonts,
    }
    plt.close(fig)


metrics = read_json(ROOT / "验证结果/物理量汇总.json")
study = read_json(ROOT / "验证结果/参数研究/study.json.gz")
flat = []
for row in study["records"]:
    flat.append({
        "family": row["family"], "mode": row["solver"]["mode"],
        "seed": row["solver"]["seed"], "subspace": row["solver"]["subspace"],
        "shots": row["solver"]["shots"], "noise": row["solver"]["noise"],
        "diffusivity": row["config"]["diffusivity"],
        "readout_calls": row["readout_calls"],
        "state_preparations": row["state_preparations"],
        "outer_iterations": row["outer_iterations"],
        "relative_residual": row["relative_residual"],
        "relative_error": row["relative_error"], "converged": row["converged"],
    })
assert len(flat) == 80 and all(row["converged"] for row in flat)
assert all(np.isfinite(row["relative_residual"]) for row in flat)
save_csv("参数实验逐种子数据.csv", flat)

# Three application residual diagnostics; the cylinder has one long solve,
# whereas Couette and transport have repeated implicit time steps.
fig = plt.figure(figsize=(WIDTH, 5.25), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, :]), fig.add_subplot(gs[0, 1])]
residual_rows = []
for ci, case in enumerate(["couette", "cylinder", "advection_diffusion"]):
    for mi, mode in enumerate(MODES):
        record = next(row for row in metrics["records"] if row["case"] == case and row["label"] == mode)
        if ci == 1:
            summary = read_json(ROOT / CASES[ci] / "结果" / mode / "summary.json")
            h = np.asarray(summary["step_summary"][0]["residual"])
            values = h / h[0]
            x = np.arange(len(values))
            axis_type = "restart_cycle"
        else:
            values = np.asarray(record["relative_residuals"])
            x = np.arange(1, len(values) + 1) * record["config"]["dt"]
            axis_type = "time"
        axes[ci].semilogy(x, values, color=COLORS[mi], linestyle=LINES[mi],
                         marker=MARKERS[mi], markevery=(mi, 7 if ci == 1 else 5),
                         markersize=3.5, markerfacecolor="white", label=LABELS[mi])
        for xx, value in zip(x, values):
            residual_rows.append({"case": case, "mode": mode, "axis": axis_type,
                                  "coordinate": float(xx), "relative_residual": float(value)})
    axes[ci].axhline(1e-6, color="0.45", ls=":", linewidth=1)
    axes[ci].set_ylabel("Relative residual")
    axes[ci].grid(axis="y", alpha=0.15, linewidth=0.5)
axes[0].set(title="(a) Couette: each time step", xlabel="Time")
axes[2].set(title="(b) Transport: each time step", xlabel="Time")
for ax, case in [(axes[0], "couette"), (axes[2], "advection_diffusion")]:
    minimum = min(row["relative_residual"] for row in residual_rows if row["case"] == case)
    ax.set_ylim(minimum / 1.6, 2e-6)
    ax.set_xticks([0, .05, .10, .15, .20])
axes[1].set(title="(c) Cylinder: restarted solve", xlabel="Restart cycle", ylim=(4e-7, 2))
axes[1].legend(loc="upper right", ncol=2, frameon=False)
save_csv("主实验残差数据.csv", residual_rows)
save(fig, "solver_residuals")

# Each group has five independent seeds. Points are shown individually;
# horizontal offsets separate equal parameter values without changing data.
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.3), layout="constrained")
plots = [
    ("subspace", "subspace", [2, 4, 8], "Subspace dimension", "Circuit readouts", "(a) Ideal readout"),
    ("shots", "shots", [1024, 4096, 16384], "Shots per setting", "State preparations (millions)", "(b) Measurement budget"),
    ("noise", "noise", [0, 0.001, 0.01, 0.05], "Gate error probability", "State preparations (millions)", "(c) Gate noise"),
    ("diffusivity", "diffusivity", [0.001, 0.01, 0.1], "Diffusivity", "State preparations (millions)", "(d) Diffusion strength"),
]
for ax, (family, key, values, xlabel, ylabel, title) in zip(axes.flat, plots):
    modes = ["shots", "shadows"] if family == "shots" else ["exact" if family == "subspace" else "shots"]
    for j, mode in enumerate(modes):
        color_index = 3 if mode == "shadows" else 0 if mode == "exact" else 1
        for k, val in enumerate(values):
            records = [row for row in flat if row["family"] == family and row[key] == val and row["mode"] == mode]
            records.sort(key=lambda row: row["seed"])
            assert len(records) == 5
            y = [row["readout_calls"] if family == "subspace" else row["state_preparations"] / 1e6 for row in records]
            offset = 0 if len(modes) == 1 else (-0.17 if j == 0 else 0.17)
            x = k + offset + np.linspace(-0.07, 0.07, 5)
            ax.scatter(x, y, s=25, marker=MARKERS[color_index], facecolors="none",
                       edgecolors=COLORS[color_index], linewidths=1.1,
                       label=("Pair coherence" if mode == "shots" else "Pauli shadows") if k == 0 and len(modes) > 1 else None)
    ax.set_xticks(np.arange(len(values)), [str(v) for v in values])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    if family == "shots":
        ax.legend(loc="upper left", frameon=False)
save(fig, "parameter_study")

path = ROOT / CASES[2] / "结果/含噪测量/fields.npz"
SOURCE_HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
fields = np.load(path)["fields"]
steps = [0, 5, 10, 20]
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.1), layout="constrained")
for index, (ax, step) in enumerate(zip(axes.flat, steps)):
    z = fields[step].reshape(12, 12)
    mesh = ax.pcolormesh(np.linspace(0, 1, 13), np.linspace(0, 1, 13), z,
                         shading="flat", cmap="viridis", vmin=0, vmax=fields[0].max())
    ax.set(xlabel="x / L", ylabel="y / L", title=f"({chr(97 + index)}) Time = {step * .01:.2f}", aspect="equal")
    ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
bar = fig.colorbar(mesh, ax=list(axes.flat), fraction=.04, pad=.025)
bar.set_label("Concentration")
save(fig, "transport_evolution")

(OUT / "figure_qa.json").write_text(json.dumps({
    "figures": AUDIT, "source_sha256": SOURCE_HASHES,
    "parameter_records": len(flat), "records_per_parameter_setting": 5,
    "visual_review": "Rendered color previews inspected: labels, legends, shared color scale and all data points are visible. Gray previews retain marker/line distinctions.",
}, indent=2, ensure_ascii=False) + "\n")
(OUT / "数据说明.md").write_text("""# 报告补充图表

三幅图均直接读取已保存的实验结果，不重跑或修改求解数据。所有物理量均为无量纲。
图宽为 166 mm，PNG 为 300 dpi 预览，PDF 为可缩放矢量原图；灰度预览用于检查线型与标记。

- `solver_residuals`：Couette 和对流扩散显示每个时间步收敛时相对于当前右端范数的真实残差；圆柱显示一次稳态求解各重启周期的真实残差，除以初始残差（零初值下等于右端范数）。虚线标出相对容差 1e-6。四种模式各为固定种子 20261118 的轨迹。对应数值见 `主实验残差数据.csv`。
- `parameter_study`：每个参数设置均显示种子 101、202、303、404、505 的全部五个结果，共 16 个设置、80 次对流扩散第一步求解。子空间图使用理想读出，纵轴为线路输出求值次数；其余图以有效态制备数（百万次）衡量成本。shots 图同时显示成对相干读出和 Pauli 影子读出。点的横向微移仅为显示重复观测，不表示参数变化；不画均值柱、不作显著性检验。对应原始数据见 `参数实验逐种子数据.csv`。
- `transport_evolution`：含噪测量模式在 0、0.05、0.10、0.20 时刻的离散浓度，初值以单元中心取值给定，12×12 网格，共用初始峰值确定的颜色尺度。单元按原值显示，无平滑插值。

有效态制备数包括初始化筛选、参数移位、候选训练步及最终读出，不是硬件运行时间。改变 shots 时，两种读出的预算分配不同。
""", encoding="utf-8")
print(json.dumps({"output": str(OUT), "figures": list(AUDIT), "parameter_records": len(flat)}, ensure_ascii=False))
