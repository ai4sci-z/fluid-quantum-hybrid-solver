"""Reproducible experiments for the three applications and solver controls."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
import scipy
from common.problems import couette, couette_reference, cylinder, advection_diffusion
from common.qls import QLSConfig, QuantumLinearSolver
from common.solvers import LinearSystem

CASES = {"couette": "01、启动Couette流", "cylinder": "02、二维圆柱势流",
         "advection_diffusion": "03、涡旋中的对流扩散"}


def relative(x, ref):
    return float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-30))


def provenance():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "source_sha256": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for folder in ["common","experiments"]
                              for p in (ROOT/folder).glob("*.py")}}


def build(case, config):
    if case == "couette":
        A, forcing, y = couette(config, sparse_output=True)
        initial = np.zeros(len(y))
        coordinates = {"y": y}
    elif case == "cylinder":
        system, reference, r, theta = cylinder(config, sparse_output=True)
        A, forcing, initial = system.A, system.b, np.zeros_like(system.b)
        coordinates = {"r":r, "theta":theta, "analytic":reference}
    else:
        A, initial, x, y, divergence = advection_diffusion(config, sparse_output=True)
        forcing = np.zeros_like(initial)
        coordinates = {"x":x,"y":y,"velocity_divergence":divergence}
    return sparse.csr_matrix(A), forcing, initial, coordinates


def run_case(case, solver_config, label):
    directory = ROOT/CASES[case]
    config = json.loads((directory/"config.json").read_text())
    output = directory/"结果"/label
    if output.exists():
        raise FileExistsError(output)
    A, forcing, state, coordinates = build(case, config)
    classical = state.copy()
    steps = 1 if case == "cylinder" else int(config["steps"])
    exact_solve = factorized(A.tocsc())
    solver = QuantumLinearSolver(solver_config)
    fields, references, logs = [state.copy()], [classical.copy()], []
    started = perf_counter()
    for step in range(1,steps+1):
        b = forcing if case == "cylinder" else state + forcing
        result = solver.solve(LinearSystem(A,b,case,{"step":step}))
        state = result.x
        classical = exact_solve(forcing if case == "cylinder" else classical+forcing)
        fields.append(state.copy()); references.append(classical.copy())
        logs.append({"step":step,"residual":result.residual_history,
                     "relative_error_vs_classical":relative(state,classical),
                     "metadata":result.metadata})
    fields, references = np.array(fields),np.array(references)
    metrics = {
        "all_steps_converged": all(x["metadata"]["converged"] for x in logs),
        "failed_steps":[x["step"] for x in logs if not x["metadata"]["converged"]],
        "unknowns":len(state), "steps":steps,
        "final_relative_error_vs_classical":relative(state,classical),
        "max_relative_error_vs_classical":max(x["relative_error_vs_classical"] for x in logs),
        "outer_iterations":sum(x["metadata"]["outer_iterations"] for x in logs),
        "vqls_calls":sum(x["metadata"]["vqls_calls"] for x in logs),
        "readout_calls":sum(x["metadata"]["readout_calls"] for x in logs),
        "state_preparations":sum(x["metadata"]["measurement_totals"].get("state_preparations",0) for x in logs),
        "seconds":perf_counter()-started}
    if case == "couette":
        coordinates["analytic"] = couette_reference(coordinates["y"],config["dt"]*steps,config)
        metrics["analytic_error"]=relative(state,coordinates["analytic"])
        metrics["classical_analytic_error"]=relative(classical,coordinates["analytic"])
    if case == "cylinder":
        metrics["analytic_error"]=relative(state,coordinates["analytic"])
        metrics["classical_analytic_error"]=relative(classical,coordinates["analytic"])
    if case == "advection_diffusion":
        mass = fields.sum(axis=1)*config["length"]**2/len(state)
        variance = fields.var(axis=1)
        coordinates.update(mass=mass,variance=variance)
        metrics.update(relative_mass_drift=float(np.max(abs(mass-mass[0]))/abs(mass[0])),
                       minimum=float(fields.min()),max_variance_increment=float(np.diff(variance).max()))
    summary = {"case":case,"label":label,"config":config,"solver":asdict(solver_config),
               "metrics":metrics,"provenance":provenance(),
               "step_summary":[{k:v for k,v in x.items() if k!="metadata"} for x in logs]}
    output.mkdir(parents=True)
    np.savez_compressed(output/"fields.npz",fields=fields,classical_fields=references,**coordinates)
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    with gzip.open(output/"solver_log.json.gz","wt",encoding="utf-8") as f:
        json.dump(logs,f,ensure_ascii=False,allow_nan=False)
    print(json.dumps({"case":case,"label":label,**metrics},ensure_ascii=False),flush=True)
    return summary


def controls(output):
    """Known-solution and paper-type Poiseuille controls, including single VQLS."""
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    for n in [4,8,16]:
        dy=1/(n+1); y=np.arange(1,n+1)*dy
        A=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))*.01/dy**2
        b=np.full(n,.001)
        true=.05*y*(1-y)
        for mode in ["exact","shots","shadows"]:
            c=QLSConfig(mode=mode,seed=100+n,shots=8192,subspace=4,rtol=1e-7)
            solver=QuantumLinearSolver(c)
            direction,training=solver.vqls(A,b)
            z=A@direction; single=direction*(b@z/(z@z))
            refined,refinement=solver.iterative(A,b,rtol=1e-7)
            hybrid=solver.solve(LinearSystem(sparse.csr_matrix(A),b))
            record={"n":n,"mode":mode,"config":asdict(c),
                    "single_error":relative(single,true),"refined_error":relative(refined,true),
                    "hybrid_error":relative(hybrid.x,true),"refinement":refinement,
                    "single_training":training,"hybrid":hybrid.metadata,
                    "hybrid_residual":hybrid.residual_history,
                    "y":y.tolist(),"analytic":true.tolist(),"single":single.tolist(),
                    "refined":refined.tolist(),"hybrid_x":hybrid.x.tolist()}
            records.append(record)
            print("control",n,mode,record["single_error"],record["refined_error"],record["hybrid_error"],flush=True)
    with gzip.open(output/"controls.json.gz","wt") as f: json.dump(records,f)
    (output/"provenance.json").write_text(json.dumps(provenance(),indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=[*CASES,"all","controls"],default="all")
    p.add_argument("--mode",choices=["exact","shots","shadows"],default="exact")
    p.add_argument("--noise",type=float,default=0)
    p.add_argument("--shots",type=int,default=4096)
    p.add_argument("--seed",type=int,default=20261118)
    p.add_argument("--subspace",type=int,default=4)
    p.add_argument("--rtol",type=float,default=1e-6)
    p.add_argument("--label",required=True)
    args=p.parse_args()
    if args.case=="controls":
        controls(ROOT/"验证结果"/args.label); return
    c=QLSConfig(mode=args.mode,noise=args.noise,shots=args.shots,seed=args.seed,
                subspace=args.subspace,rtol=args.rtol)
    for case in CASES if args.case=="all" else [args.case]:
        run_case(case,c,args.label)


if __name__=="__main__": main()
