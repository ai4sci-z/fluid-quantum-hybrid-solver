"""Generate publication-sized figures directly from saved experiment data."""
from pathlib import Path
import sys,json,gzip,warnings
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from common.physics_validation import cylinder_fields,couette_diagnostics
from common.problems import couette_reference
OUT=ROOT/'图表';OUT.mkdir(exist_ok=True)
COL=['#0072B2','#D55E00','#009E73','#CC79A7'];MARK=['o','s','^','D']
MODES=['理想量子模拟','有限测量','含噪测量','影子测量'];LABELS=['Ideal','Finite shots','Noisy shots','Pauli shadows']
CASES=['01、启动Couette流','02、二维圆柱势流','03、涡旋中的对流扩散']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.4,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
AUDITS={}
def load(i,mode=0):
 p=ROOT/CASES[i]/'结果'/MODES[mode]
 return np.load(p/'fields.npz'),json.loads((p/'summary.json').read_text())
def new(rows=1,cols=2,height=2.7):
 return plt.subplots(rows,cols,figsize=(6.45,height),layout='constrained')
def save(fig,name):
 fig.canvas.draw(); renderer=fig.canvas.get_renderer(); box=fig.bbox
 issues=[]
 texts=[]
 for a in fig.axes:
  texts += [a.title,a.xaxis.label,a.yaxis.label,a.xaxis.offsetText,a.yaxis.offsetText]+list(a.texts)
  texts += [t.label1 for t in a.xaxis.get_major_ticks() if min(a.get_xlim()) <= t.get_loc() <= max(a.get_xlim())]
  texts += [t.label1 for t in a.yaxis.get_major_ticks() if min(a.get_ylim()) <= t.get_loc() <= max(a.get_ylim())]
  if a.get_legend():texts+=list(a.get_legend().get_texts())
 for t in texts:
  if t.get_visible() and t.get_text():
   b=t.get_window_extent(renderer)
   if b.x0<box.x0-2 or b.y0<box.y0-2 or b.x1>box.x1+2 or b.y1>box.y1+2:issues.append(t.get_text())
 AUDITS[name]={'outside_text':issues,'inches':list(fig.get_size_inches()),'minimum_font_pt':min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text())}
 if issues:raise RuntimeError((name,issues))
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=200)
 Image.open(OUT/f'{name}.png').convert('L').save(OUT/f'{name}_gray.png')
 plt.close(fig)

# Couette velocity development and independent error components.
f,s=load(0);config=s['config'];fig,ax=new()
y=np.r_[0,f['y'],1]
for j,k in enumerate([10,20,40]):
 ax[0].plot(np.r_[0,f['classical_fields'][k],1],y,color=COL[j],label=f't = {k*config["dt"]:.2f}')
 ax[0].plot(np.r_[0,f['fields'][k],1],y,MARK[j],ms=3,color=COL[j],mfc='white')
ax[0].set(xlabel='Velocity u / U',ylabel='Height y / H',title='Velocity profiles')
ax[0].legend(loc='lower right',frameon=False)
for i in range(4):
 a,st=load(0,i);err=np.linalg.norm(a['fields'][1:]-a['classical_fields'][1:],axis=1)/np.linalg.norm(a['classical_fields'][1:],axis=1)
 ax[1].semilogy(np.arange(1,41)*.005,err,color=COL[i],marker=MARK[i],markevery=8,ms=3,label=LABELS[i])
ax[1].set(xlabel='Time t',ylabel='Relative error to discrete reference',title='Accumulated solver error')
ax[1].legend(frameon=False,loc='upper left',ncol=2,fontsize=7);ax[1].set_ylim(top=8e-6);save(fig,'couette')
# Cylinder field and Cp.
f,s=load(1);c=s['config'];v,met=cylinder_fields(c,f['fields'][-1]);fig,ax=new(height=3.05)
re=np.linspace(1,4,c['radial_cells']+1);te=np.linspace(0,2*np.pi,c['angular_cells']+1)
X=re[:,None]*np.cos(te);Y=re[:,None]*np.sin(te)
im=ax[0].pcolormesh(X,Y,np.hypot(v['ur'],v['ut']),cmap='viridis',shading='flat',vmin=0,vmax=2)
ax[0].add_patch(plt.Circle((0,0),1,fc='white',ec='.4',lw=.7));ax[0].set_aspect('equal')
ax[0].set(xlabel='x / a',ylabel='y / a',title='Speed |u| / U');fig.colorbar(im,ax=ax[0],shrink=.75)
theta=np.linspace(0,2*np.pi,300);ax[1].plot(theta/np.pi,1-4*np.sin(theta)**2,color='.25',label='Analytical')
for i in [0,2]:
 a,_=load(1,i);vi,_=cylinder_fields(c,a['fields'][-1]);ax[1].plot(vi['theta']/np.pi,vi['cp'],MARK[i],color=COL[i],ms=4,mfc='none',label=LABELS[i])
ax[1].set(xlabel=r'Angle $\theta / \pi$',ylabel=r'$C_p$',title='Surface pressure coefficient');ax[1].legend(frameon=False,loc='lower center',ncol=3,fontsize=7);ax[1].set_ylim(bottom=-4.1);save(fig,'cylinder')
# Transport heatmaps: no smoothing, same scale for concentrations.
f,s=load(2,2);fig,ax=new(2,2,5.0)
vals=[f['fields'][0].reshape(12,12),f['classical_fields'][-1].reshape(12,12),f['fields'][-1].reshape(12,12),(f['fields'][-1]-f['classical_fields'][-1]).reshape(12,12)]
for k,(a,z,title) in enumerate(zip(ax.flat,vals,['Initial concentration','Classical, t = 0.20','Noisy quantum, t = 0.20','Quantum minus classical'])):
 lim=np.max(abs(z));im=a.imshow(z,origin='lower',extent=[0,1,0,1],cmap='RdBu_r' if k==3 else 'viridis',vmin=-lim if k==3 else 0,vmax=lim if k==3 else vals[0].max(),interpolation='nearest')
 a.set(xlabel='x / L',ylabel='y / L',title=title);fig.colorbar(im,ax=a,fraction=.046,pad=.03)
save(fig,'transport')
# residual histories for cylinder and Poiseuille control.
fig,ax=new(height=2.9)
for i in range(4):
 p=ROOT/CASES[1]/'结果'/MODES[i]/'summary.json';s=json.loads(p.read_text());h=np.array(s['step_summary'][0]['residual']);ax[0].semilogy(np.arange(len(h)),h/h[0],color=COL[i],marker=MARK[i],markevery=9,ms=3,label=LABELS[i])
ax[0].axhline(1e-6,color='.5',ls=':',lw=.8);ax[0].set(xlabel='Restart cycle',ylabel='Relative residual',title='Cylinder: actual full-system residual');ax[0].legend(frameon=False)
with gzip.open(ROOT/'验证结果/Poiseuille验证/controls.json.gz','rt') as g:co=json.load(g)
rr=[r for r in co if r['mode']=='exact'];x=np.array([r['n'] for r in rr])
for k,(key,lab) in enumerate([('single_error','Single VQLS'),('refined_error','Iterative-QLS'),('hybrid_error','Subspace + Iterative-QLS')]):
 ax[1].semilogy(x,[r[key] for r in rr],MARK[k],color=COL[k],ms=5,label=lab)
ax[1].set(xlabel='Poiseuille unknowns',ylabel='Relative solution error',title='Fixed optimization budget');ax[1].set_xticks(x);ax[1].legend(frameon=False,loc='center left');save(fig,'solver_controls')
# discretization.
d=json.loads((ROOT/'验证结果/离散核验/summary.json').read_text());fig,ax=new(2,2,4.7)
ax[0,0].loglog([1/(r['n']+1) for r in d['couette_space']],[r['relative_error'] for r in d['couette_space']],'o-',color=COL[0]);ax[0,0].set(xlabel='Grid spacing h',ylabel='Relative velocity error',title='Couette: space, dt = 0.00025')
ax[0,1].loglog([r['dt'] for r in d['couette_time']],[r['relative_error'] for r in d['couette_time']],'s-',color=COL[1]);ax[0,1].set(xlabel='Time step',ylabel='Relative velocity error',title='Couette: time, 127 unknowns')
for j,(key,lab) in enumerate([('weighted_potential_error','Potential'),('weighted_velocity_error','Velocity')]):
 ax[1,0].loglog([3/r['nr'] for r in d['cylinder']],[r[key] for r in d['cylinder']],MARK[j]+'-',color=COL[j],label=lab)
ax[1,0].set(xlabel='Radial spacing',ylabel='Weighted relative error',title='Cylinder: mesh refinement');ax[1,0].legend(frameon=False)
a=d['transport_manufactured'];ax[1,1].loglog([1/r['n'] for r in a],[r['perturbation_relative_error'] for r in a],'^-',color=COL[2]);ax[1,1].set(xlabel='Grid spacing h',ylabel='Relative perturbation error',title='Transport: manufactured solution');
for a,xx in zip(ax.flat,[[1/65,1/33,1/17],[.0025,.005,.01,.02],[.125,.25,.5],[1/32,1/16,1/8]]):
 a.set_xticks(xx,[f'{x:.3g}' for x in xx]);a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
save(fig,'discretization')
# Seed-level sensitivity, show every observation.
with gzip.open(ROOT/'验证结果/参数研究/study.json.gz','rt') as g:data=json.load(g)
fig,ax=new(1,3,2.8)
for idx,(family,key,axislabel,values) in enumerate([('subspace','subspace','Subspace dimension',[2,4,8]),('shots','shots','Shots per setting',[1024,4096,16384]),('noise','noise','Gate error probability',[0,.001,.01,.05])]):
 for k,val in enumerate(values):
  rec=[r for r in data['records'] if r['family']==family and r['solver'][key]==val and (family!='shots' or r['solver']['mode']=='shots')]
  y=[r['readout_calls'] if family=='subspace' else r['state_preparations']/1e6 for r in rec]
  ax[idx].scatter(np.full(len(y),k)+np.linspace(-.10,.10,len(y)),y,marker=MARK[idx],s=22,color=COL[idx],alpha=.8)
 ax[idx].set_xticks(range(len(values)),[str(v) for v in values]);ax[idx].set(xlabel=axislabel,ylabel='Circuit readouts' if family=='subspace' else 'State preparations (millions)',title=['Ideal readout','Coherence readout','4096 shots per setting'][idx])
save(fig,'sensitivity')
fig,ax=new(height=3.05)
for j,mode in enumerate(['shots','shadows']):
 for k,p in enumerate([0,.001,.01,.05]):
  xx=[];med=[];lo=[];hi=[]
  for shot in [256,1024,4096,16384]:
   vals=[r['direction_error_vs_ideal'] for r in data['readouts'] if r['mode']==mode and r['noise']==p and r['shots']==shot];xx.append(shot);q=np.quantile(vals,[.25,.5,.75]);lo.append(q[0]);med.append(q[1]);hi.append(q[2])
  ax[j].plot(xx,med,MARK[k]+'-',ms=4,color=COL[k],label=f'p = {p:g}');ax[j].fill_between(xx,lo,hi,color=COL[k],alpha=.09)
 ax[j].set(xscale='log',yscale='log',xlabel='Shots per setting',ylabel='Direction error to ideal pure state',title=['Pair-coherence measurements','Local-Pauli shadows'][j]);ax[j].legend(frameon=False,fontsize=7)
save(fig,'readout_error')
# Conservation is a distinct physical diagnostic.
fig,ax=new(height=2.7)
for i in range(4):
 a,s=load(2,i);t=np.arange(21)*.01
 ax[0].plot(t,(a['mass']/a['mass'][0]-1)*1e6,color=COL[i],marker=MARK[i],markevery=5,ms=3,label=LABELS[i])
 ax[1].plot(t,a['variance']/a['variance'][0],color=COL[i],marker=MARK[i],markevery=5,ms=3,label=LABELS[i])
ax[0].set(xlabel='Time',ylabel='Relative mass change (ppm)',title='Conservative transport');ax[0].legend(frameon=False)
ax[1].set(xlabel='Time',ylabel='Variance / initial variance',title='Mixing and diffusion');save(fig,'conservation')
(OUT/'图表核验.json').write_text(json.dumps(AUDITS,indent=2,ensure_ascii=False))
(OUT/'数据说明.md').write_text('图表直接读取各算例保存的 fields.npz、summary.json 和验证结果。8幅图均采用 6.45 英寸原始宽度，适用于报告正文。参数研究每个设置显示5个种子，读出误差使用20个种子的中位数及四分位区间，不作显著性检验。主实验每种模式为一次固定种子轨迹。PNG用于预览，PDF和SVG为矢量源图。所有量均为无量纲；测量次数为有效态制备数，不代表量子运行耗时。\n')
print('Created',len(AUDITS),'figures')
