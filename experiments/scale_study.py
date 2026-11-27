"""Sparse-grid hybrid QLS study with per-step checkpoints and saved baselines.

Every new hybrid result calls QuantumLinearSolver. Classical solutions are used
only for error and matched-cost comparisons. Existing archived runs are read,
never overwritten. Run --suite --resume to finish the full declared plan.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from time import perf_counter

# Set before NumPy/BLAS is imported; independent runs need only one BLAS thread.
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from common.qls import QLSConfig, QuantumLinearSolver
from common.solvers import LinearSystem
from common.classical_krylov import ClassicalKrylovSolver
from common.problems import advection_diffusion
from common.physics_validation import cylinder_fields
from experiments.run_study import build, provenance, CASES, relative
from experiments.collect_metrics import transport_diagnostics

DEFAULT=ROOT/'验证结果/规模研究'
BASESEED=20261118
MODES={'exact':('exact',0.,'理想量子模拟'), 'shots':('shots',0.,'有限测量'),
       'noisy':('shots',.001,'含噪测量')}


def atomic_json(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def config_for(case, grid):
    c=json.loads((ROOT/CASES[case]/'config.json').read_text())
    if case=='advection_diffusion':c.update(nx=grid,ny=grid)
    else:c.update(radial_cells=grid,angular_cells=2*grid)
    return c


def run(case,grid,mode,seed,output,resume=False,max_restarts=250):
    label=f'{case}_{grid}_{mode}_{seed}'
    dest=output/label
    final=dest/'summary.json'
    config=config_for(case,grid)
    md,noise,oldlabel=MODES[mode]
    qconfig=QLSConfig(mode=md,noise=noise,shots=4096,seed=seed,subspace=4,
                      rtol=1e-6,atol=1e-12,max_restarts=max_restarts)
    if final.exists():
        if not resume:raise FileExistsError(final)
        saved=json.loads(final.read_text())
        assert saved['config']==config and saved['solver']==asdict(qconfig)
        print('complete',label,flush=True);return saved
    if dest.exists() and not resume:raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    t0=perf_counter(); A,forcing,initial,coords=build(case,config);assembly_seconds=perf_counter()-t0
    assert sparse.isspmatrix_csr(A)
    source=provenance()
    t0=perf_counter(); direct=factorized(A.tocsc());factor_seconds=perf_counter()-t0
    sparse_meta={'nnz':int(A.nnz),'csr_bytes':int(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes),
                 'dense_equivalent_bytes':int(A.shape[0]**2*8),
                 'assembly_seconds':assembly_seconds,'classical_factorization_seconds':factor_seconds,
                 'data_sha256':hash_array(A.data),'indices_sha256':hash_array(A.indices),
                 'indptr_sha256':hash_array(A.indptr)}
    steps=20 if case=='advection_diffusion' else 1
    archival=grid==12 and seed==BASESEED and max_restarts==250
    old=ROOT/CASES[case]/'结果'/oldlabel
    old_summary=json.loads((old/'summary.json').read_text()) if archival else None
    if archival:
        # Validate all physical/solver settings before reusing a previous trajectory.
        assert old_summary['config']==config
        assert all(old_summary['solver'].get(k)==v for k,v in asdict(qconfig).items())
        oldfields=np.load(old/'fields.npz')['fields']
        with gzip.open(old/'solver_log.json.gz','rt') as f:oldlogs=json.load(f)
    checkpoint=dest/'checkpoint.npz'; status=dest/'checkpoint.json'
    solver=QuantumLinearSolver(qconfig)
    if checkpoint.exists():
        saved=json.loads(status.read_text())
        assert saved['config']==config and saved['solver']==asdict(qconfig)
        assert saved['source_sha256']==source['source_sha256'],'Source changed during incomplete run'
        z=np.load(checkpoint);fields=list(z['fields']);classical=list(z['classical_fields'])
        solver.rng.bit_generator.state=saved['rng_state']
        cumulative_seconds=saved['hybrid_seconds']
    else:
        fields=[initial.copy()];classical=[initial.copy()];cumulative_seconds=0.
    records=[]
    for n in range(1,len(fields)):
        with gzip.open(dest/f'step_{n:03}.json.gz','rt') as f:records.append(json.load(f))
    for step in range(len(fields),steps+1):
        b=forcing if case=='cylinder' else fields[-1]+forcing
        t0=perf_counter()
        if archival:
            state=oldfields[step].copy();qlog=oldlogs[step-1];qmeta=qlog['metadata'];history=qlog['residual']
            quantum_seconds=None
        else:
            result=solver.solve(LinearSystem(A,b,case,{'step':step}))
            state=result.x;qmeta=result.metadata;history=result.residual_history
            quantum_seconds=perf_counter()-t0;cumulative_seconds+=quantum_seconds
        actual=float(np.linalg.norm(b-A@state)/np.linalg.norm(b))
        assert np.isfinite(state).all()
        t0=perf_counter();ref=direct(forcing if case=='cylinder' else classical[-1]+forcing);direct_seconds=perf_counter()-t0
        t0=perf_counter();control=ClassicalKrylovSolver(qconfig).solve(LinearSystem(A,b,case));control_seconds=perf_counter()-t0
        cmeta=control.metadata
        rec={'step':step,'relative_error_vs_classical':relative(state,ref),
             'actual_relative_residual':actual,'hybrid_seconds':quantum_seconds,
             'classical_direct_seconds':direct_seconds,'classical_matched_seconds':control_seconds,
             'residual':history,'metadata':qmeta,
             'matched_gmres':{'relative_residual':float(np.linalg.norm(b-A@control.x)/np.linalg.norm(b)),
                  'residual':control.residual_history,'metadata':cmeta}}
        records.append(rec);fields.append(state.copy());classical.append(ref.copy())
        with gzip.open(dest/f'step_{step:03}.json.gz','wt') as f:json.dump(rec,f,ensure_ascii=False,allow_nan=False)
        tmp=dest/'checkpoint.tmp.npz';np.savez_compressed(tmp,fields=np.array(fields),classical_fields=np.array(classical));tmp.replace(checkpoint)
        atomic_json(status,{'config':config,'solver':asdict(qconfig),'source_sha256':source['source_sha256'],
                          'rng_state':solver.rng.bit_generator.state,'hybrid_seconds':cumulative_seconds,'completed_steps':step})
        print(label,'step',step,'converged',qmeta['converged'],'outer',qmeta['outer_iterations'],
              'residual',f'{actual:.3g}','seconds',quantum_seconds,flush=True)
    arr=np.array(fields);refs=np.array(classical)
    metrics={'unknowns':len(initial),'steps':steps,'all_steps_converged':all(x['metadata']['converged'] for x in records),
             'failed_steps':[x['step'] for x in records if not x['metadata']['converged']],
             'max_relative_residual':max(x['actual_relative_residual'] for x in records),
             'final_relative_error_vs_classical':relative(arr[-1],refs[-1]),
             'outer_iterations':sum(x['metadata']['outer_iterations'] for x in records),
             'matched_classical_outer_iterations':sum(x['matched_gmres']['metadata']['outer_iterations'] for x in records),
             'vqls_calls':sum(x['metadata']['vqls_calls'] for x in records),
             'readout_calls':sum(x['metadata']['readout_calls'] for x in records),
             'state_preparations':sum(x['metadata']['measurement_totals'].get('state_preparations',0) for x in records),
             'arnoldi_matvecs':sum(sum(i['subspace_dimension'] for i in x['metadata']['inner']) for x in records),
             'residual_matvecs':sum(x['metadata']['outer_iterations'] for x in records),
             'hybrid_seconds':old_summary['metrics']['seconds'] if archival else cumulative_seconds,
             'hybrid_seconds_source':'archived_original_environment' if archival else 'current_local_simulator',
             'matched_classical_seconds':sum(x['classical_matched_seconds'] for x in records),
             'classical_direct_seconds':sum(x['classical_direct_seconds'] for x in records),
             'max_qubits':max(t['qubits'] for x in records for t in x['metadata']['training'])}
    if case=='advection_diffusion':
        metrics.update(transport_diagnostics(config,arr));coords.update(mass=arr.mean(axis=1),variance=arr.var(axis=1))
    else:
        _,qm=cylinder_fields(config,arr[-1]);_,cm=cylinder_fields(config,refs[-1]);metrics['physics']=qm;metrics['classical_physics']=cm
    np.savez_compressed(dest/'fields.npz',fields=arr,classical_fields=refs,**coords)
    summary={'case':case,'grid':grid,'mode':mode,'seed':seed,'config':config,'solver':asdict(qconfig),
             'metrics':metrics,'matrix':sparse_meta,'provenance':source,
             'source_kind':'archived_hybrid_trajectory' if archival else 'new_full_hybrid_trajectory',
             'archived_path':str(old.relative_to(ROOT)) if archival else None,
             'archived_provenance':old_summary['provenance'] if archival else None}
    atomic_json(final,summary)
    checkpoint.unlink();status.unlink()
    return summary


def classical_ref(n,dt,dest):
    label=f'transport_n{n}_dt{dt:.7f}'
    p=dest/(label+'.npz')
    if p.exists():return np.load(p)['final']
    cfg=config_for('advection_diffusion',n);cfg.update(dt=dt,steps=round(.2/dt))
    A,c,x,y,_=advection_diffusion(cfg,sparse_output=True);f=factorized(A.tocsc())
    for _ in range(cfg['steps']):c=f(c)
    np.savez_compressed(p,final=c.reshape(n,n),x=x,y=y)
    return c.reshape(n,n)


def physical_study(output):
    dest=output/'精度参考';dest.mkdir(exist_ok=True)
    # Fixed small time step for all space comparisons; a separate halving check
    # records temporal sensitivity on both 48 and 96 grids.
    fine=classical_ref(96,.000625,dest);space=[];time=[]
    for n in [12,24,48]:
        c=classical_ref(n,.000625,dest);ratio=96//n
        restricted=fine.reshape(n,ratio,n,ratio).mean(axis=(1,3))
        space.append({'n':n,'reference_n':96,'dt':.000625,'relative_difference':relative(c,restricted)})
    for n in [48,96]:
        c=classical_ref(n,.000625,dest);finer=classical_ref(n,.0003125,dest)
        time.append({'n':n,'dt':.000625,'reference_dt':.0003125,'relative_difference':relative(c,finer)})
    main=[]
    for p in sorted(output.glob('advection_diffusion_*/summary.json')):
        s=json.loads(p.read_text());n=s['grid'];q=np.load(p.parent/'fields.npz')['fields'][-1].reshape(n,n)
        ratio=96//n;restricted=fine.reshape(n,ratio,n,ratio).mean(axis=(1,3))
        main.append({'run':p.parent.name,'n':n,'mode':s['mode'],'seed':s['seed'],
                     'main_dt':.01,'reference_dt':.000625,'reference_n':96,
                     'relative_difference':relative(q,restricted),
                     'interpretation':'combined space/time discretization and algebraic differences; not exact-solution error'})
    data={'space':space,'time':time,'main_vs_reference':main,
          'interpretation':'96-grid is a numerical reference, not exact solution. Restriction is area block averaging. Spatial study holds dt=.000625; time halving is checked independently.',
          'provenance':provenance()}
    atomic_json(dest/'summary.json',data);return data


def consolidate(output):
    runs=[json.loads(p.read_text()) for p in sorted(output.glob('*/summary.json'))]
    runs=[d for d in runs if 'case' in d]
    expected=35 if output.resolve()==DEFAULT.resolve() else None
    atomic_json(output/'summary.json',{'planned_runs':expected,'completed_runs':len(runs),'runs':runs,
       'design':'Transport 12/24/48 square grids, dt=.01 and 20 steps; cylinder 12x24/24x48. Exact and finite measurements at seeds 20261118/101/202; noisy p=.001 at seed 20261118. m4, rtol1e-6.' if expected else 'Separate budget extension; each run reports its actual max_restarts, outside the fixed-budget scale comparison.','scope':'local circuit simulation, not hardware timing or demonstrated quantum speedup'})
    return runs


def verify_and_export(output):
    """Recompute residuals and summaries from saved arrays, without new QLS runs."""
    summaries=sorted(output.glob('*/summary.json'))
    runs=[(p,json.loads(p.read_text())) for p in summaries]
    runs=[(p,s) for p,s in runs if 'case' in s]
    expected={(c,g,m,seed) for c,grids in [('advection_diffusion',[12,24,48]),('cylinder',[12,24])]
              for g in grids for m in ['exact','shots'] for seed in [BASESEED,101,202]}
    expected|={(c,g,'noisy',BASESEED) for c,grids in [('advection_diffusion',[12,24,48]),('cylinder',[12,24])]
               for g in grids}
    assert {(s['case'],s['grid'],s['mode'],s['seed']) for _,s in runs}==expected
    assert len(runs)==len(expected)
    verified=[];flat=[];system_count=0
    for p,s in runs:
        case=s['case'];cfg=s['config'];m=s['metrics']
        A,forcing,initial,_=build(case,cfg)
        assert hash_array(A.data)==s['matrix']['data_sha256']
        assert hash_array(A.indices)==s['matrix']['indices_sha256']
        assert hash_array(A.indptr)==s['matrix']['indptr_sha256']
        assert sparse.isspmatrix_csr(A)
        assert s['solver']['subspace']==4 and s['solver']['max_restarts']==250
        assert s['solver']['rtol']==1e-6 and s['solver']['atol']==1e-12
        if case=='advection_diffusion':assert cfg['dt']==.01 and m['steps']==20
        z=np.load(p.parent/'fields.npz');fields=z['fields'];refs=z['classical_fields']
        assert fields.shape==refs.shape==(m['steps']+1,len(initial))
        assert np.array_equal(fields[0],initial) and np.array_equal(refs[0],initial)
        residuals=[];records=[];control_diffs=[];classical_res=[]
        qconfig=QLSConfig(**s['solver'])
        for step in range(1,len(fields)):
            with gzip.open(p.parent/f'step_{step:03}.json.gz','rt') as f:rec=json.load(f)
            b=forcing if case=='cylinder' else fields[step-1]+forcing
            bc=forcing if case=='cylinder' else refs[step-1]+forcing
            rn=float(np.linalg.norm(b-A@fields[step]));bn=float(np.linalg.norm(b))
            rr=rn/bn; residuals.append(rr);records.append(rec)
            assert np.isclose(rr,rec['actual_relative_residual'],rtol=1e-11,atol=1e-14)
            assert np.isclose(rn,rec['residual'][-1],rtol=1e-10,atol=1e-13)
            assert bool(rn<=max(qconfig.atol,qconfig.rtol*bn))==rec['metadata']['converged']
            cr=float(np.linalg.norm(bc-A@refs[step])/np.linalg.norm(bc));classical_res.append(cr)
            assert cr<1e-12
            assert np.isclose(relative(fields[step],refs[step]),rec['relative_error_vs_classical'],rtol=1e-12,atol=1e-14)
            control=ClassicalKrylovSolver(qconfig).solve(LinearSystem(A,b,case))
            old=rec['matched_gmres']
            assert control.metadata['outer_iterations']==old['metadata']['outer_iterations']
            diff=float(np.max(np.abs(np.array(control.residual_history)-old['residual'])))
            control_diffs.append(diff);assert diff<1e-11*max(bn,1.)
            assert control.metadata['converged']
        system_count+=m['steps']
        assert np.isclose(max(residuals),m['max_relative_residual'],rtol=1e-12,atol=1e-14)
        assert np.isclose(relative(fields[-1],refs[-1]),m['final_relative_error_vs_classical'],rtol=1e-12,atol=1e-14)
        assert m['all_steps_converged']==all(r['metadata']['converged'] for r in records)
        for key in ['outer_iterations','vqls_calls','readout_calls']:
            assert m[key]==sum(r['metadata'][key] for r in records)
        assert m['matched_classical_outer_iterations']==sum(r['matched_gmres']['metadata']['outer_iterations'] for r in records)
        assert m['state_preparations']==sum(r['metadata']['measurement_totals'].get('state_preparations',0) for r in records)
        assert m['max_qubits']==max(t['qubits'] for r in records for t in r['metadata']['training'])==2
        archive_equal=None
        if s['source_kind']=='archived_hybrid_trajectory':
            old=ROOT/s['archived_path']
            archive_equal=bool(np.array_equal(fields,np.load(old/'fields.npz')['fields']))
            assert archive_equal
            with gzip.open(old/'solver_log.json.gz','rt') as f:oldlogs=json.load(f)
            assert all(r['metadata']==o['metadata'] and r['residual']==o['residual'] for r,o in zip(records,oldlogs))
        verified.append({'run':p.parent.name,'steps':m['steps'],'all_steps_converged':m['all_steps_converged'],
                         'max_recomputed_relative_residual':max(residuals),
                         'max_classical_reference_residual':max(classical_res),
                         'max_matched_classical_history_difference':max(control_diffs),
                         'archived_arrays_identical':archive_equal})
        row={'run':p.parent.name,'case':case,'grid':s['grid'],'mode':s['mode'],'seed':s['seed'],'source_kind':s['source_kind']}
        row.update({k:v for k,v in m.items() if isinstance(v,(str,int,float,bool))})
        row.update({k:s['matrix'][k] for k in ['nnz','csr_bytes','dense_equivalent_bytes']})
        if case=='cylinder':row['velocity_error_vs_analytic']=m['physics']['weighted_velocity_error']
        flat.append(row)
    assert system_count==434
    extension=[]
    for p in sorted((output/'预算扩展').glob('*/summary.json')):
        s=json.loads(p.read_text())
        with gzip.open(p.parent/'step_001.json.gz','rt') as f:new=json.load(f)
        with gzip.open(output/p.parent.name/'step_001.json.gz','rt') as f:old=json.load(f)
        prefix_equal=(old['residual']==new['residual'][:len(old['residual'])]
                      and old['metadata']['inner']==new['metadata']['inner'][:len(old['metadata']['inner'])]
                      and old['metadata']['training']==new['metadata']['training'][:len(old['metadata']['training'])])
        assert prefix_equal
        A,b,_,_=build(s['case'],s['config']);state=np.load(p.parent/'fields.npz')['fields'][-1]
        rr=float(np.linalg.norm(b-A@state)/np.linalg.norm(b))
        assert np.isclose(rr,s['metrics']['max_relative_residual'],rtol=1e-12)
        extension.append({'run':p.parent.name,'max_restarts':s['solver']['max_restarts'],
                          'outer_iterations':s['metrics']['outer_iterations'],'converged':s['metrics']['all_steps_converged'],
                          'relative_residual':rr,'first_250_cycles_identical':prefix_equal})
    ph=json.loads((output/'精度参考'/'summary.json').read_text())
    fine=np.load(output/'精度参考'/'transport_n96_dt0.0006250.npz')['final']
    for d in ph['space']:
        n=d['n'];ratio=96//n;ref=fine.reshape(n,ratio,n,ratio).mean(axis=(1,3))
        state=np.load(output/'精度参考'/f'transport_n{n}_dt0.0006250.npz')['final']
        assert np.isclose(relative(state,ref),d['relative_difference'],rtol=1e-12)
    for d in ph['time']:
        n=d['n'];a=np.load(output/'精度参考'/f'transport_n{n}_dt0.0006250.npz')['final']
        b=np.load(output/'精度参考'/f'transport_n{n}_dt0.0003125.npz')['final']
        assert np.isclose(relative(a,b),d['relative_difference'],rtol=1e-12)
    fields=list(dict.fromkeys(k for row in flat for k in row))
    with (output/'run_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    audit={'verified_runs':len(runs),'verified_systems':system_count,
           'fully_converged_runs':sum(s['metrics']['all_steps_converged'] for _,s in runs),
           'failed_runs':[p.parent.name for p,s in runs if not s['metrics']['all_steps_converged']],
           'checks':'Rebuilt sparse matrices and hashes; recomputed every hybrid residual from fields; verified independent direct trajectories; reran matched classical GMRES for each actual hybrid RHS; checked metadata totals, qubits, archive identity, numerical-reference restriction and budget-extension prefix.',
           'runs':verified,'budget_extension':extension,'physical_reference_values_verified':True,
           'provenance':provenance()}
    atomic_json(output/'verification.json',audit)
    print('Verified',len(runs),'runs and',system_count,'linear systems; exported run_metrics.csv',flush=True)
    return audit


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--resume',action='store_true')
    p.add_argument('--suite',action='store_true');p.add_argument('--physical-only',action='store_true')
    p.add_argument('--verify',action='store_true',help='Verify saved scale-suite arrays and export a flat metrics CSV')
    p.add_argument('--max-restarts',type=int,default=250)
    p.add_argument('--case',choices=['advection_diffusion','cylinder'],default='advection_diffusion')
    p.add_argument('--grid',type=int,default=48);p.add_argument('--mode',choices=list(MODES),default='exact');p.add_argument('--seed',type=int,default=BASESEED)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.verify:verify_and_export(args.output);return
    if args.physical_only:physical_study(args.output);return
    if args.suite:
        if args.max_restarts!=250:p.error('--suite fixes max-restarts=250; use a separate output and single-case run for a budget extension')
        jobs=[(c,g,m,seed) for c,grids in [('advection_diffusion',[12,24,48]),('cylinder',[12,24])]
              for g in grids for m in ['exact','shots'] for seed in [BASESEED,101,202]]
        jobs += [(c,g,'noisy',BASESEED)
                 for c,grids in [('advection_diffusion',[12,24,48]),('cylinder',[12,24])]
                 for g in grids]
        # First prove the two largest-grid cases, then process the full plan.
        priority=[('advection_diffusion',48,'exact',BASESEED),('cylinder',24,'exact',BASESEED)]
        jobs=priority+[x for x in jobs if x not in priority]
        for job in jobs:
            run(*job,args.output,resume=args.resume);consolidate(args.output)
        physical_study(args.output)
    else:run(args.case,args.grid,args.mode,args.seed,args.output,args.resume,args.max_restarts)
    runs=consolidate(args.output)
    print('Completed runs:',len(runs),flush=True)

if __name__=='__main__':main()
