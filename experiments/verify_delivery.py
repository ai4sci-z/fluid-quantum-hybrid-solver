"""Recompute saved application experiments in an isolated clean source tree."""
import argparse,hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CASES=['01、启动Couette流','02、二维圆柱势流','03、涡旋中的对流扩散']
MODES=[('理想量子模拟','exact',0),('有限测量','shots',0),('含噪测量','shots',.001),('影子测量','shadows',0)]

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--full-rerun',action='store_true');args=parser.parse_args()
 selected=MODES if args.full_rerun else MODES[:1]
 records=[]
 with tempfile.TemporaryDirectory(prefix='fluid-reproduction-') as tmp:
  target=Path(tmp)
  for folder in ['common','experiments','tests']:
   shutil.copytree(ROOT/folder,target/folder,ignore=shutil.ignore_patterns('__pycache__'))
  for case in CASES:
   (target/case).mkdir();shutil.copy2(ROOT/case/'config.json',target/case/'config.json')
  test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=target,text=True,capture_output=True)
  if test.returncode:raise RuntimeError(test.stderr)
  for label,mode,noise in selected:
   command=[sys.executable,'experiments/run_study.py','--case','all','--mode',mode,'--noise',str(noise),'--label',label]
   process=subprocess.run(command,cwd=target,text=True,capture_output=True)
   if process.returncode:raise RuntimeError(process.stdout+process.stderr)
   for case in CASES:
    saved=np.load(ROOT/case/'结果'/label/'fields.npz');new=np.load(target/case/'结果'/label/'fields.npz')
    maximum=float(np.max(np.abs(saved['fields']-new['fields'])))
    scale=max(float(np.max(np.abs(saved['fields']))),1.)
    summary=json.loads((target/case/'结果'/label/'summary.json').read_text())
    assert maximum<=1e-11*scale,(case,label,maximum)
    assert summary['metrics']['all_steps_converged'],(case,label)
    records.append({'case':case,'mode':label,'max_absolute_field_difference':maximum,'all_steps_converged':True})
   print('Verified',label,flush=True)
 report={'scope':'all 12 application runs' if args.full_rerun else '3 ideal application runs',
         'isolated_copy':True,'unit_tests_passed':True,'unit_test_output':test.stderr,
         'current_source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for f in ['common','experiments','tests'] for p in (ROOT/f).glob('*.py')},'runs':records}
 (ROOT/'验证结果/交付复跑核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print('All reproduction checks passed',flush=True)

if __name__=='__main__':main()
