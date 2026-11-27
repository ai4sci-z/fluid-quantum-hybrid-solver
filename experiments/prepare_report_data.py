"""从已保存数据生成报告数表及可供汇总的 CSV，不改变计算结果。"""
from pathlib import Path
import csv, gzip, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'报告源文件'/'数据表'; OUT.mkdir(exist_ok=True)
records=json.loads((ROOT/'验证结果/物理量汇总.json').read_text())['records']
disc=json.loads((ROOT/'验证结果/离散核验/summary.json').read_text())
with gzip.open(ROOT/'验证结果/参数研究/study.json.gz','rt') as f:study=json.load(f)
CASE={'couette':'Couette','cylinder':'圆柱势流','advection_diffusion':'对流扩散'}
DIR={'couette':'01、启动Couette流','cylinder':'02、二维圆柱势流','advection_diffusion':'03、涡旋中的对流扩散'}
def label(v):return v.replace('理想量子模拟','理想态')
def sci(v,d=3):
 if v==0:return '$0$'
 a,b=f'{v:.{d-1}e}'.split('e');return f'${a}\\times10^{{{int(b)}}}$'
def tex(name,caption,columns,rows,align=None,note=''):
 text=[r'\par','\\begin{table}[!htbp]\\centering\\small',f'\\caption{{{caption}}}\\label{{tab:d-{name}}}',f'\\begin{{tabular}}{{{align or "l"+"r"*(len(columns)-1)}}}\\toprule',' & '.join(columns)+r'\\\midrule']
 text+=[' & '.join(map(str,r))+r'\\' for r in rows]
 text += [r'\bottomrule\end{tabular}']
 if note:text += [r'\par\smallskip\parbox{\linewidth}{\footnotesize '+note+'}']
 text += [r'\end{table}',r'\par']
 (OUT/(name+'.tex')).write_text('\n'.join(text)+'\n')
def csvout(name,rows):
 with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[]; flat=[]
for r in records:
 s=json.loads((ROOT/DIR[r['case']]/'结果'/r['label']/'summary.json').read_text())['metrics']
 rows.append([CASE[r['case']],label(r['label']),sci(r['final_relative_error_vs_classical']),sci(r['max_step_relative_residual']),r['outer_iterations'],s['vqls_calls']])
 flat.append(dict(算例=CASE[r['case']],模式=label(r['label']),末态相对解误差=r['final_relative_error_vs_classical'],最大步相对残差=r['max_step_relative_residual'],重启总数=r['outer_iterations'],VQLS调用次数=s['vqls_calls'],线路求值次数=s['readout_calls'],有效态制备次数=r['state_preparations']))
tex('solver_summary','12 组主实验的求解精度与迭代次数',['算例','模式',r'$\varepsilon_{\mathrm{alg}}$',r'$\max\varepsilon_r$','重启数','VQLS 次数'],rows,'llrrrr',r'瞬态问题的重启数和 VQLS 次数按全部时间步累加；圆柱为一次稳态求解。每种模式使用一个固定种子。')
csvout('主实验汇总',flat)
rows=[]
for mode in ['有限测量','含噪测量','影子测量']:
 rr=[r for r in records if r['label']==mode]
 rows.append([mode,*[f"{r['state_preparations']/1e6:.3f}" for r in rr]])
tex('resources','主实验的有效态制备总数（百万次）',['模式','Couette：40 步','圆柱：1 次','输运：20 步'],rows)
rr=[r for r in records if r['case']=='couette'];r=rr[0]
rows=[['连续解析解','---',sci(r['analytic_wall_shear'][0],5),f"{r['analytic_wall_shear'][1]:.7f}"],['经典直接解',f"{100*r['classical_analytic_relative_error']:.6f}",sci(r['classical_physical']['lower_wall_shear'],5),f"{r['classical_physical']['upper_wall_shear']:.7f}"]]
for r in rr:rows.append([label(r['label']),f"{100*r['analytic_relative_error']:.6f}",sci(r['physical']['lower_wall_shear'],5),f"{r['physical']['upper_wall_shear']:.7f}"])
tex('couette_physical','Couette 流末时刻速度与壁面剪切',['结果',r'速度误差/\%',r'下壁 $\tau_{xy}$',r'上壁 $\tau_{xy}$'],rows,note='速度误差以连续解析解为参照；剪切取密度为 1，沿同一坐标方向求导。')
rr=[r for r in records if r['case']=='cylinder'];r=rr[0]
rows=[]
for name,p in [('经典直接解',r['classical_physical'])]+[(label(r['label']),r['physical']) for r in rr]:
 rows.append([name,f"{100*p['weighted_potential_error']:.6f}",f"{100*p['weighted_velocity_error']:.6f}",f"{p['surface_cp_rms_error']:.7f}"])
tex('cylinder_physical','圆柱势流相对于解析解的误差',['模式',r'势函数误差/\%',r'速度误差/\%',r'$C_p$ 均方根误差'],rows,note='势函数与速度采用极坐标单元面积加权二范数；压力系数使用表面采样点的均方根差。')
rr=[r for r in records if r['case']=='advection_diffusion'];r=rr[0]
rows=[]
for name,p in [('经典直接解',r['classical_physical'])]+[(label(r['label']),r['physical']) for r in rr]:
 rows.append([name,sci(p['relative_mass_drift']),sci(p['final_minimum'],5),f"{p['final_maximum']:.8f}",f"{p['final_variance']:.10f}"])
tex('transport_physical','输运全过程质量漂移及末时刻浓度统计',['模式','最大质量漂移','最低浓度','最高浓度','方差'],rows,note='质量漂移为各时刻相对初始总质量的最大绝对变化；极值与方差取末时刻。')
physical=[]
for r in records:
 row=dict(算例=CASE[r['case']],模式=label(r['label']));row.update(r['physical']);physical.append(row)
keys=list(dict.fromkeys(k for r in physical for k in r))
with (OUT/'主实验物理量.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(physical)
tex('couette_discretization','Couette 流的空间与时间误差',['研究','内点数',r'$\Delta t$',r'速度误差/\%'],[[kind,str(r['n']),f"{r['dt']:g}",f"{100*r['relative_error']:.5f}"] for family,kind in [('couette_space','空间加密'),('couette_time','时间加密')] for r in disc[family]],'lrrr')
tex('cylinder_discretization','圆柱势流的网格加密结果',['网格',r'势函数误差/\%',r'速度误差/\%',r'$C_p$ 均方根误差'],[[f"${r['nr']}\\times{r['nt']}$",f"{100*r['weighted_potential_error']:.5f}",f"{100*r['weighted_velocity_error']:.5f}",f"{r['surface_cp_rms_error']:.6f}"] for r in disc['cylinder']])
rows=[]
for r in disc['transport_manufactured']:rows.append(['制造解',f"${r['n']}^2$",f"{r['dt']:g}",f"{100*r['perturbation_relative_error']:.4f}"])
for r in disc['transport_space']:rows.append(['Gaussian 空间',f"${r['n']}^2$",'0.00125',f"{100*r['relative_error_vs_fine_cell_average']:.4f}"])
for r in disc['transport_time']:rows.append(['Gaussian 时间',f"${r['n']}^2$",f"{r['dt']:g}",f"{100*r['relative_error_vs_small_dt']:.4f}"])
tex('transport_discretization','输运离散核验的数值结果',['研究','网格',r'$\Delta t$',r'误差或差异/\%'],rows,'lrrr',r'制造解以非平凡扰动范数归一化；空间研究参照 $48^2$ 网格的单元平均；时间研究参照同网格 $\Delta t=0.000625$ 的结果。不同组的参照各不相同。')
all_disc=[dict(研究=k,**v) for k,a in disc.items() for v in a];keys=list(dict.fromkeys(k for r in all_disc for k in r))
with (OUT/'离散核验.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(all_disc)
groups={}
for r in study['records']:
 fam=r['family']; key={'subspace':'subspace','shots':'shots','noise':'noise','diffusivity':'diffusivity'}[fam]
 v=r['config'][key] if fam=='diffusivity' else r['solver'][key]
 groups.setdefault((fam,r['solver']['mode'],v),[]).append(r)
rows=[];export=[]
for (fam,mode,v),rr in groups.items():
 assert len(rr)==5 and all(r['converged'] for r in rr)
 exact=mode=='exact';cost=np.array([r['readout_calls'] if exact else r['state_preparations']/1e6 for r in rr]);restart=[r['outer_iterations'] for r in rr]
 setting={'subspace':f'$m={v}$','shots':f'$S={v}$','noise':f'$p={v:g}$','diffusivity':f'$\\kappa={v:g}$'}[fam]
 name={'subspace':'子空间','shots':'测量数','noise':'门噪声','diffusivity':'扩散系数'}[fam]
 row=[name,setting,{'exact':'理想态','shots':'成对测量','shadows':'影子测量'}[mode],str(int(np.median(cost))) if exact else f'{np.median(cost):.3f}',f'{cost.min():.0f}--{cost.max():.0f}' if exact else f'{cost.min():.3f}--{cost.max():.3f}',str(min(restart)) if min(restart)==max(restart) else f'{min(restart)}--{max(restart)}']
 rows.append(row);export.append(dict(研究=name,参数=v,模式=mode,样本数=5,成本单位='线路求值次' if exact else '百万次态制备',成本中位数=float(np.median(cost)),成本最小=float(cost.min()),成本最大=float(cost.max()),重启最小=min(restart),重启最大=max(restart),最大相对残差=max(r['relative_residual'] for r in rr)))
tex('parameter_summary','16 组参数设置的成本与重启次数（每组 5 个种子）',['研究','参数','模式','中位数','最小--最大','重启数'],rows,'lllrrr',r'子空间研究的成本单位为线路求值次数，其余为百万次有效态制备。所有 80 次求解均达到相对残差 $10^{-6}$。')
csvout('参数研究汇总',export)
raw=[]
for r in study['records']:
 raw.append(dict(研究=r['family'],模式=r['solver']['mode'],种子=r['solver']['seed'],子空间=r['solver']['subspace'],每设置测量数=r['solver']['shots'],噪声概率=r['solver']['noise'],扩散系数=r['config']['diffusivity'],相对残差=r['relative_residual'],相对解误差=r['relative_error'],重启数=r['outer_iterations'],线路求值次数=r['readout_calls'],有效态制备次数=r['state_preparations']))
csvout('参数研究全部数据',raw)
rows=[];ex=[]
for mode in ['shots','shadows']:
 for p in [0,.001,.01,.05]:
  vals=[]
  for s in [256,1024,4096,16384]:
   rr=[r['direction_error_vs_ideal'] for r in study['readouts'] if r['mode']==mode and r['noise']==p and r['shots']==s];assert len(rr)==20
   q=np.quantile(rr,[.25,.5,.75]); vals.append(f'{q[1]:.4f}')
   ex.append(dict(模式=mode,噪声概率=p,每设置测量数=s,样本数=20,四分位25=float(q[0]),中位数=float(q[1]),四分位75=float(q[2])))
  rows.append(['成对测量' if mode=='shots' else '影子测量',f'{p:g}',*vals])
tex('readout_summary','固定线路方向读出误差的中位数（每格 20 个种子）',['模式',r'$p$','$S=256$','$S=1024$','$S=4096$','$S=16384$'],rows,'lrrrrr')
csvout('固定线路读出汇总',ex)
(OUT/'README.md').write_text('数表由 experiments/prepare_report_data.py 直接读取已有实验数据生成。主实验来源为 验证结果/物理量汇总.json 及各模式 summary.json；离散核验来源为 验证结果/离散核验/summary.json；参数和读出研究来源为 验证结果/参数研究/study.json.gz。CSV 保留原始精度，LaTeX 表格按展示精度四舍五入。未重新运行求解器。\n')
print('Generated',len(list(OUT.glob('*.tex'))),'tables and',len(list(OUT.glob('*.csv'))),'CSV files')
