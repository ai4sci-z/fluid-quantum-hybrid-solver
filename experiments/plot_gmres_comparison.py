"""Matched residual histories and cumulative work from the saved controls."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'验证结果/GMRES对照/comparison.json').read_text())
out=ROOT/'图表/补充实验';out.mkdir(exist_ok=True,parents=True)
font_manager.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
plt.rcParams.update({'font.family':'Arial Unicode MS','font.size':9,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
modes=['理想量子模拟','有限测量','含噪测量','影子测量'];colors=['#0072B2','#D55E00','#009E73','#CC79A7'];styles=['-','--','-.',':']
fig,ax=plt.subplots(1,2,figsize=(166/25.4,65/25.4),layout='constrained')
for mode,color,ls in zip(modes,colors,styles):
 r=next(r for r in d['records'] if r['case']=='cylinder' and r['mode']==mode)
 y=r['quantum_residual_history'];ax[0].semilogy(range(len(y)),y,color=color,ls=ls,label=mode.replace('量子模拟','态'))
r=next(r for r in d['records'] if r['case']=='cylinder');y=r['classical_residual_history'];ax[0].semilogy(range(len(y)),y,color='#333333',lw=1,label='匹配 GMRES(4)')
ax[0].axhline(1e-6,color='#777777',ls=':',lw=.7);ax[0].set_xlabel('外层周期');ax[0].set_ylabel('原系统相对残差');ax[0].set_title('圆柱：相同矩阵与右端');ax[0].legend(frameon=False)
cases=['couette','cylinder','advection_diffusion'];labels=['Couette\n40 步','圆柱\n1 次','输运\n20 步']
for j,(mode,color,marker) in enumerate(zip(modes,colors,['o','s','^','D'])):
 vals=[next(a for a in d['aggregates'] if a['case']==c and a['mode']==mode)['quantum_cycles'] for c in cases]
 ax[1].scatter(np.arange(3)+(j-1.5)*.12,vals,c=color,marker=marker,s=26)
vals=[next(a for a in d['aggregates'] if a['case']==c)['classical_cycles'] for c in cases]
ax[1].scatter(np.arange(3),vals,c='#333333',marker='_',s=180,linewidths=2)
ax[1].set_xticks(range(3),labels);ax[1].set_ylabel('累计外层周期');ax[1].set_ylim(0,180);ax[1].set_title('同容差下的外层工作');ax[1].grid(axis='y',color='#e5e7eb')
fig.savefig(out/'gmres_comparison.png',dpi=250);fig.savefig(out/'gmres_comparison.pdf');plt.close(fig)
from PIL import Image
with Image.open(out/'gmres_comparison.png') as im:im.convert('L').save(out/'gmres_comparison_gray.png')
rows=[]
for c,name in zip(cases,['Couette，40 步','圆柱，1 次','输运，20 步']):
 a=[next(a for a in d['aggregates'] if a['case']==c and a['mode']==mode) for mode in modes]
 rows.append(name+'&'+str(a[0]['classical_cycles'])+'&'+'&'.join(str(x['quantum_cycles']) for x in a)+r'\\')
(ROOT/'报告源文件/数据表/gmres_cycles.tex').write_text(r'''\begin{table}[!htbp]\centering\small
\caption{244 个匹配系统的累计外层周期，包含首个 Arnoldi 周期。}\label{tab:d-gmres}
\begin{tabular}{lrrrrr}\toprule
算例&经典 GMRES(4)&理想态&有限测量&含噪测量&影子测量\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
''')
print('GMRES figures and table written')
