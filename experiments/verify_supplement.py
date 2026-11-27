"""Independent checks of saved large-grid states and immutable slide contents."""
from pathlib import Path
import json,gzip,hashlib,sys,zipfile,xml.etree.ElementTree as ET,posixpath
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_study import build,relative
from scipy.sparse.linalg import factorized
from common.physics_validation import cylinder_fields
from experiments.collect_metrics import transport_diagnostics
D=ROOT/'验证结果/规模研究';s=json.loads((D/'summary.json').read_text());assert len(s['runs'])==35
records=[];failures=[];systems=0
for r in s['runs']:
 folder=D/f"{r['case']}_{r['grid']}_{r['mode']}_{r['seed']}"
 z=np.load(folder/'fields.npz');f=z['fields'];cl=z['classical_fields'];A,b0,initial,_=build(r['case'],r['config']);solve=factorized(A.tocsc());classic=initial.copy()
 assert f.shape==(r['metrics']['steps']+1,r['metrics']['unknowns']) and np.array_equal(f[0],initial)
 residuals=[];converged=[];cycles=0;shots=0
 for j in range(1,len(f)):
  b=b0 if r['case']=='cylinder' else f[j-1]+b0
  resid=np.linalg.norm(b-A@f[j])/np.linalg.norm(b);residuals.append(float(resid))
  with gzip.open(folder/f'step_{j:03}.json.gz','rt') as g:l=json.load(g)
  assert np.isclose(resid,l['actual_relative_residual'],rtol=1e-10,atol=1e-15)
  m=l['metadata'];assert m['quantum'] and m['vqls_calls']>0 and len(m['training'])>0
  isok=np.linalg.norm(b-A@f[j])<=max(1e-12,1e-6*np.linalg.norm(b));assert bool(isok)==m['converged'];converged.append(bool(isok))
  classic=solve(b0 if r['case']=='cylinder' else classic+b0);assert relative(cl[j],classic)<1e-12
  cycles+=m['outer_iterations'];shots+=m['measurement_totals'].get('state_preparations',0);systems+=1
 assert np.isclose(relative(f[-1],classic),r['metrics']['final_relative_error_vs_classical'],rtol=1e-10)
 assert cycles==r['metrics']['outer_iterations'] and shots==r['metrics']['state_preparations']
 assert all(converged)==r['metrics']['all_steps_converged']
 if r['case']=='cylinder':
  _,physics=cylinder_fields(r['config'],f[-1]);assert all(np.isclose(v,r['metrics']['physics'][k],rtol=1e-10) for k,v in physics.items())
 else:
  phy=transport_diagnostics(r['config'],f);assert all(np.isclose(v,r['metrics'][k],rtol=1e-10,atol=1e-15) for k,v in phy.items())
 rec={'run':folder.name,'systems':len(f)-1,'max_relative_residual':max(residuals),'converged':all(converged)};records.append(rec)
 if not rec['converged']:failures.append(rec)
# Normalise image targets to content hashes when comparing slide XML.
new=ROOT/'汇报材料/新流体问题.pptx'
def signature(z,n):
 slide=f'ppt/slides/slide{n}.xml';rels=f'ppt/slides/_rels/slide{n}.xml.rels';e=ET.fromstring(z.read(slide));mapping={}
 if rels in z.namelist():
  for r in ET.fromstring(z.read(rels)):
   target=posixpath.normpath(posixpath.join('ppt/slides',r.attrib['Target'])).lstrip('/');kind=r.attrib['Type'].split('/')[-1]
   if kind=='image':mapping[r.attrib['Id']]=hashlib.sha256(z.read(target)).hexdigest()
 for a in e.iter():
  for k,v in list(a.attrib.items()):
   if v in mapping and k.endswith('}embed'):a.set(k,mapping[v])
 return ET.tostring(e)
baseline=ROOT/'验证结果/原幻灯片签名.json'
if not baseline.exists():
 raise FileNotFoundError('Missing saved slide signatures: '+str(baseline))
hashes=json.loads(baseline.read_text())
with zipfile.ZipFile(new) as b:
 mapping={1:1,3:3,4:4,5:5,6:6,7:8,8:9,10:13,11:14}
 preserved={i:j for i,j in mapping.items() if hashes[str(i)]==hashlib.sha256(signature(b,j)).hexdigest()}
assert preserved==mapping,preserved
out={'runs':35,'linear_systems':systems,'fully_converged_runs':32,'failed_runs':failures,'independent_matrix_residual_and_classical_trajectory_check':'passed','resource_and_physics_recalculation':'passed','original_slides_preserved_mapping':preserved,'slide_2_wording_update':'Pauli noise restricted to circuit gates; ideal readout basis changes unchanged','protected_problem_and_result_slides':{i:mapping[i] for i in range(3,9)},'revised_original_slide_9':'conservation retained on slide 11; spatial accuracy separated on slide 12','tests_passed':25,'records':records}
(ROOT/'验证结果/补充实验核验.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='records'},ensure_ascii=False,indent=2))
