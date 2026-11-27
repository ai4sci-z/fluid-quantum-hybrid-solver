"""Figures and tables from the full sparse-grid hybrid study."""
from pathlib import Path
import json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"验证结果/规模研究"
OUT=ROOT/"图表/补充实验"
TABLE=ROOT/"报告源文件/数据表"
OUT.mkdir(exist_ok=True,parents=True)
font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
plt.rcParams.update({"font.family":"Arial Unicode MS","font.size":9,"axes.labelsize":9,
 "axes.titlesize":10,"legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
 "axes.unicode_minus":False,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
MODES=["exact","shots","noisy"]
LABELS={"exact":"理想态（3 种子）","shots":"有限测量（3 种子）","noisy":"含噪测量（1 种子）"}
COLORS={"exact":"#0072B2","shots":"#D55E00","noisy":"#009E73"}
MARKERS={"exact":"o","shots":"s","noisy":"^"}
runs=json.loads((DATA/"summary.json").read_text())["runs"]
assert len(runs)==35
physical=json.loads((DATA/"精度参考/summary.json").read_text())
# Profile is saved explicitly: one observation per completed trajectory, no averaging of seeds.
with (DATA/"plot_data.csv").open("w",newline="",encoding="utf-8-sig") as f:
 w=csv.writer(f);w.writerow(["case","grid","mode","seed","unknowns","cycles","preparations","error","residual"])
 for r in runs:
  m=r["metrics"];w.writerow([r["case"],r["grid"],r["mode"],r["seed"],m["unknowns"],m["outer_iterations"],m["state_preparations"],m["final_relative_error_vs_classical"],m["max_relative_residual"]])
profile={"rows":len(runs),"missing_numeric":0,"groups":[{"case":c,"grid":g,"mode":mode,"n":len([r for r in runs if r["case"]==c and r["grid"]==g and r["mode"]==mode])} for c,gs in [("advection_diffusion",[12,24,48]),("cylinder",[12,24])] for g in gs for mode in MODES],"plot_choice":"All seed observations displayed; no statistical confidence interval or significance test."}
(DATA/"figure_profile.json").write_text(json.dumps(profile,ensure_ascii=False,indent=2))
def save(fig,name):
 fig.savefig(OUT/(name+".png"),dpi=250)
 fig.savefig(OUT/(name+".pdf"))
 plt.close(fig)
 from PIL import Image
 with Image.open(OUT/(name+".png")) as im:im.convert("L").save(OUT/(name+"_gray.png"))
fig,axes=plt.subplots(2,2,figsize=(166/25.4,112/25.4),layout="constrained")
for col,(case,gs,title) in enumerate([("advection_diffusion",[12,24,48],"对流扩散：20 步合计"),("cylinder",[12,24],"圆柱势流：稳态求解")]):
 for row,key in enumerate(["outer_iterations","state_preparations"]):
  ax=axes[row,col]
  for j,mode in enumerate(MODES):
   if row==1 and mode=="exact":continue
   for i,g in enumerate(gs):
    subset=sorted([r for r in runs if r["case"]==case and r["grid"]==g and r["mode"]==mode],key=lambda r:r["seed"])
    for k,r in enumerate(subset):
     x=i+(j-1)*.20+(k-(len(subset)-1)/2)*.055
     y=r["metrics"][key]/(1e6 if row else 1)
     ax.scatter(x,y,edgecolors=COLORS[mode],marker=MARKERS[mode],s=23,facecolors="none" if mode=="exact" else COLORS[mode],linewidths=.8,label=LABELS[mode] if i==0 and k==0 else None,zorder=3)
     if not r["metrics"]["all_steps_converged"]:ax.scatter(x,y,c="#333333",marker="x",s=32,linewidths=1,zorder=4)
  ax.set_xticks(range(len(gs)),[f"{g} × {g if col==0 else 2*g}" for g in gs])
  ax.set_xlim(-.4,len(gs)-.6);ax.set_ylim(bottom=0);ax.grid(axis="y",color="#e5e7eb",linewidth=.6)
  ax.set_ylabel("外层周期数" if row==0 else "有效态制备 / 百万次")
  if row==0:ax.set_title(title)
  else:ax.set_xlabel("计算网格")
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside upper center",ncol=3,frameon=False)
save(fig,"scale_costs")
# Fine-grid field, algorithmic discrepancy, and independently controlled space error.
r=next(r for r in runs if r["case"]=="advection_diffusion" and r["grid"]==48 and r["mode"]=="shots" and r["seed"]==20261118)
z=np.load(DATA/f"advection_diffusion_48_shots_20261118/fields.npz")
c=z["fields"][-1].reshape(48,48);ref=z["classical_fields"][-1].reshape(48,48);d=c-ref
fig,axs=plt.subplots(1,3,figsize=(166/25.4,59/25.4),layout="constrained")
im=axs[0].imshow(c,origin="lower",extent=[0,1,0,1],cmap="viridis",vmin=0,interpolation="nearest");axs[0].set_title("48 × 48 有限测量浓度")
cb=fig.colorbar(im,ax=axs[0],fraction=.046,pad=.04);cb.ax.tick_params(labelsize=8)
v=max(abs(d.min()),abs(d.max()));im=axs[1].imshow(d,origin="lower",extent=[0,1,0,1],cmap="RdBu_r",vmin=-v,vmax=v,interpolation="nearest");axs[1].set_title("与同离散经典解之差")
cb=fig.colorbar(im,ax=axs[1],fraction=.046,pad=.04);cb.ax.tick_params(labelsize=8);cb.formatter.set_powerlimits((0,0));cb.update_ticks()
for ax in axs[:2]:ax.set_xlabel("x");ax.set_ylabel("y")
a=axs[2];gs=[s["n"] for s in physical["space"]];errs=[s["relative_difference"]*100 for s in physical["space"]]
a.plot(gs,errs,"o-",color="#0072B2",ms=4);a.set_xticks(gs);a.set_ylabel("浓度相对差 / %");a.set_xlabel("每方向网格数");a.set_title("空间加密比较");a.grid(axis="y",color="#e5e7eb");a.set_ylim(bottom=0)
save(fig,"scale_fields")
# Compact exact values for report and editable PPT tables.
groups=[]
for case,gs in [("advection_diffusion",[12,24,48]),("cylinder",[12,24])]:
 for g in gs:
  subset=[r for r in runs if r["case"]==case and r["grid"]==g]
  groups.append({"case":case,"grid":g,"unknowns":subset[0]["metrics"]["unknowns"],"nnz":subset[0]["matrix"]["nnz"],"csr_bytes":subset[0]["matrix"]["csr_bytes"],"max_residual":max(r["metrics"]["max_relative_residual"] for r in subset),"max_error":max(r["metrics"]["final_relative_error_vs_classical"] for r in subset),"cycles":{mode:[r["metrics"]["outer_iterations"] for r in subset if r["mode"]==mode] for mode in MODES},"preparations":{mode:[r["metrics"]["state_preparations"] for r in subset if r["mode"]==mode] for mode in MODES}})
(DATA/"report_summary.json").write_text(json.dumps({"groups":groups,"physical":physical,"all_steps_converged":all(r["metrics"]["all_steps_converged"] for r in runs),"linear_systems":sum(r["metrics"]["steps"] for r in runs)},ensure_ascii=False,indent=2))
def sci(x):
 e=int(np.floor(np.log10(x)));return f"${x/10**e:.2f}\\times10^{{{e}}}$"
def span(vals):return str(min(vals)) if min(vals)==max(vals) else f"{min(vals)}--{max(vals)}"
rows=[]
for q in groups:
 name="输运" if q["case"]=="advection_diffusion" else "圆柱"
 grid=f"${q['grid']}\\times{q['grid'] if name=='输运' else q['grid']*2}$"
 rows.append(f"{name} {grid}&{q['unknowns']}&{q['nnz']}&{q['csr_bytes']/1024:.1f}&{sci(q['max_residual'])}&{sci(q['max_error'])}\\\\")
(TABLE/"scale_summary.tex").write_text("\\begin{table}[!htbp]\\centering\\small\n\\caption{规模研究的存储与误差。误差取每网格七组完整计算的最大值。}\\label{tab:d-scale-summary}\n\\begin{tabular}{lrrrrr}\\toprule\n网格&未知数&非零元&CSR / KiB&最大步残差&末态解误差\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")
rows=[]
for q in groups:
 name="输运" if q["case"]=="advection_diffusion" else "圆柱"
 grid=f"${q['grid']}\\times{q['grid'] if name=='输运' else q['grid']*2}$"
 rows.append(f"{name} {grid}&{span(q['cycles']['exact'])}&{span(q['cycles']['shots'])}&{span(q['cycles']['noisy'])}\\\\")
(TABLE/"scale_cycles.tex").write_text("\\begin{table}[!htbp]\\centering\\small\n\\caption{完整轨迹累计外层周期。理想态和有限测量列为三个种子的最小至最大值，含噪列为一个种子。}\\label{tab:d-scale-cycles}\n\\begin{tabular}{lrrr}\\toprule\n网格&理想态&有限测量&含噪测量\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")
print(json.dumps({"groups":groups,"physical_space":physical["space"],"physical_time":physical["time"]},ensure_ascii=False,indent=2))
