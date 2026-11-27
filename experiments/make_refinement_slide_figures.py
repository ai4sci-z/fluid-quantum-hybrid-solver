"""Presentation figures from saved full hybrid trajectories and independent reference studies."""
from pathlib import Path
import json,hashlib,sys,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common.physics_validation import cylinder_fields
OUT=ROOT/'汇报材料/图源/网格加密';OUT.mkdir(parents=True,exist_ok=True)
D=ROOT/'验证结果/规模研究'
font_manager.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
plt.rcParams.update({'font.family':'Arial Unicode MS','font.size':14,'axes.labelsize':14,'axes.titlesize':16,'legend.fontsize':12,'xtick.labelsize':12,'ytick.labelsize':12,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.8})
checks={};sources={}
def source(p):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def save(fig,name):
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always');fig.canvas.draw()
  assert not [x for x in w if 'Glyph' in str(x.message)],w
 renderer=fig.canvas.get_renderer();out=[]
 texts=list(fig.texts)
 for a in fig.axes:
  texts.extend([a.title,a.xaxis.label,a.yaxis.label])
  texts.extend(t for v,t in zip(a.get_xticks(),a.get_xticklabels()) if min(a.get_xlim())<=v<=max(a.get_xlim()))
  texts.extend(t for v,t in zip(a.get_yticks(),a.get_yticklabels()) if min(a.get_ylim())<=v<=max(a.get_ylim()))
  if a.get_legend():texts.extend(a.get_legend().get_texts())
 for txt in texts:
  if not txt.get_visible() or not txt.get_text():continue
  b=txt.get_window_extent(renderer)
  # Tick labels outside axes are intentional; inspect against entire figure.
  if b.x0 < -1 or b.y0 < -1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1:out.append(txt.get_text())
 assert not out,(name,out)
 fig.savefig(OUT/(name+'.png'),dpi=240);fig.savefig(OUT/(name+'.pdf'))
 checks[name]={'bounds':'passed','missing_glyphs':0,'inches':list(fig.get_size_inches()),'font_size_min_pt':12}
 plt.close(fig)
 from PIL import Image
 with Image.open(OUT/(name+'.png')) as im:im.convert('L').save(OUT/(name+'_gray.png'))
def cyl(n):
 folder=D/f'cylinder_{n}_exact_20261118';s=json.loads(source(folder/'summary.json').read_text());f=np.load(source(folder/'fields.npz'))['fields'][-1];v,m=cylinder_fields(s['config'],f);return s,v,m
co,cv,cm=cyl(12);fi,fv,fm=cyl(24)
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.28]})
r=np.linspace(1,4,25);t=np.linspace(0,2*np.pi,49);X=r[:,None]*np.cos(t);Y=r[:,None]*np.sin(t)
im=ax[0].pcolormesh(X,Y,np.hypot(fv['ur'],fv['ut']),cmap='viridis',vmin=0,vmax=2,shading='flat',rasterized=True)
ax[0].add_patch(plt.Circle((0,0),1,facecolor='white',edgecolor='#777777',lw=.8));ax[0].set_aspect('equal');ax[0].set(xlabel='x / a',ylabel='y / a',title='24 × 48 网格速度幅值');ax[0].set_xticks([-4,-2,0,2,4]);ax[0].set_yticks([-4,-2,0,2,4]);cb=fig.colorbar(im,ax=ax[0],shrink=.85,pad=.03);cb.set_label('|u| / U')
theta=np.linspace(0,2*np.pi,500);ax[1].plot(theta/np.pi,1-4*np.sin(theta)**2,color='#333333',label='解析解')
ax[1].plot(cv['theta']/np.pi,cv['cp'],'s',ms=6,mfc='none',mec='#D55E00',label='12 × 24 理想态')
ax[1].plot(fv['theta']/np.pi,fv['cp'],'o',ms=4,mfc='none',mec='#0072B2',label='24 × 48 理想态')
ax[1].set(xlabel='周向位置 θ / π',ylabel='压力系数 Cp',title='表面压力与解析解比较',ylim=(-3.35,1.35));ax[1].set_xticks([0,.5,1,1.5,2]);ax[1].grid(axis='y',color='#e5e7eb');ax[1].legend(loc='lower center',frameon=False)
save(fig,'cylinder_fine')
folder=D/'advection_diffusion_48_shots_20261118';s=json.loads(source(folder/'summary.json').read_text());z=np.load(source(folder/'fields.npz'));c=z['fields'][-1].reshape(48,48);ref=z['classical_fields'][-1].reshape(48,48);err=c-ref
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
im=ax[0].imshow(c,origin='lower',extent=[0,1,0,1],interpolation='nearest',cmap='viridis',vmin=0);cb=fig.colorbar(im,ax=ax[0],fraction=.046,pad=.03);cb.set_label('浓度 c');ax[0].set_title('48 × 48 网格末时刻浓度')
lim=np.abs(err).max()*1e6;im=ax[1].imshow(err*1e6,origin='lower',extent=[0,1,0,1],interpolation='nearest',cmap='RdBu_r',vmin=-lim,vmax=lim);cb=fig.colorbar(im,ax=ax[1],fraction=.046,pad=.03);cb.set_label('浓度差 / 10⁻⁶');ax[1].set_title('混合解减同离散经典解')
for a in ax:a.set(xlabel='x',ylabel='y');a.set_xticks([0,.25,.5,.75,1]);a.set_yticks([0,.25,.5,.75,1])
save(fig,'transport_fine')
physical=json.loads(source(D/'精度参考/summary.json').read_text());fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained')
a=physical['space'];gs=[x['n'] for x in a];es=[x['relative_difference']*100 for x in a]
ax.plot(gs,es,'o-',color='#0072B2',ms=7);ax.set_xticks(gs,[f'{n} × {n}' for n in gs]);ax.set(xlabel='计算网格',ylabel='相对细网格参考的浓度差 / %',ylim=(0,16));ax.grid(axis='y',color='#e5e7eb')
for x,y in zip(gs,es):ax.annotate(f'{y:.2f}%',(x,y),xytext=(0,10),textcoords='offset points',ha='center',fontsize=14)
save(fig,'transport_accuracy')
# Resource figures display every run with finite sampling, including failures.
runs=json.loads(source(D/'summary.json').read_text())['runs'];fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
for ax,(case,grids,title) in zip(axes,[('advection_diffusion',[12,24,48],'对流扩散：20 步累计'),('cylinder',[12,24],'圆柱势流：稳态求解')]):
 for j,(mode,color,marker,label) in enumerate([('shots','#0072B2','o','有限测量，3 种子'),('noisy','#D55E00','^','含噪测量，1 种子')]):
  for k,g in enumerate(grids):
   group=sorted([x for x in runs if x['case']==case and x['grid']==g and x['mode']==mode],key=lambda x:x['seed'])
   for q,x in enumerate(group):
    xx=k+(j-.5)*.18+(q-(len(group)-1)/2)*.045;yy=x['metrics']['state_preparations']/1e9
    ax.scatter(xx,yy,c=color,marker=marker,s=55,label=label if k==0 and q==0 else None,zorder=3)
    if not x['metrics']['all_steps_converged']:ax.scatter(xx,yy,c='#333333',marker='x',s=60,zorder=4)
 ax.set_xticks(range(len(grids)),[f'{g} × {g if case=="advection_diffusion" else 2*g}' for g in grids]);ax.set_xlim(-.35,len(grids)-.65);ax.set_ylim(bottom=0);ax.set(xlabel='计算网格',ylabel='有效态制备 / 十亿次',title=title);ax.grid(axis='y',color='#e5e7eb');ax.legend(frameon=False,loc='upper left')
save(fig,'scale_resources')
metrics={'source_sha256':sources,'cylinder':{'coarse':cm,'fine':fm,'mode':'exact','seed':20261118},'transport':{'grid':48,'mode':'shots','seed':20261118,'relative_error':s['metrics']['final_relative_error_vs_classical'],'max_abs_difference':float(np.abs(err).max()),'array_order':'j*nx+i, reshape(ny,nx), no transpose'},'accuracy':physical['space'],'time_check':physical['time'],'figure_checks':checks}
(OUT/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in metrics.items() if k!='source_sha256'},ensure_ascii=False,indent=2))
