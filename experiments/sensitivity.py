"""Controlled one-step transport solves and independent readout-error study."""
import gzip
import json
from dataclasses import asdict,replace
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from common.problems import advection_diffusion
from common.qls import QLSConfig,QuantumLinearSolver
from common.quantum import statevector,density_matrix,readout_density
from common.solvers import LinearSystem
from experiments.run_study import provenance


def main():
    out=ROOT/"验证结果"/"参数研究"
    out.mkdir(parents=True,exist_ok=False)
    base=json.loads((ROOT/"03、涡旋中的对流扩散/config.json").read_text())
    records=[]
    settings=[]
    for m in [2,4,8]:
        settings.append(("subspace",QLSConfig(subspace=m,rtol=1e-6),base))
    for mode in ["shots","shadows"]:
        for shots in [1024,4096,16384]:
            settings.append(("shots",QLSConfig(mode=mode,shots=shots,rtol=1e-6),base))
    for p in [0.,.001,.01,.05]:
        settings.append(("noise",QLSConfig(mode="shots",noise=p,shots=4096,rtol=1e-6),base))
    for diffusivity in [.001,.01,.1]:
        settings.append(("diffusivity",QLSConfig(mode="shots",shots=4096,rtol=1e-6),{**base,"diffusivity":diffusivity}))
    for family,c,config in settings:
        A,b,*_=advection_diffusion(config)
        A=sparse.csr_matrix(A); true=spsolve(A,b)
        for seed in [101,202,303,404,505]:
            c=replace(c,seed=seed,max_restarts=100)
            start=perf_counter()
            result=QuantumLinearSolver(c).solve(LinearSystem(A,b,"transport_one_step"))
            record={"family":family,"config":config,"solver":asdict(c),
                    "converged":result.metadata["converged"],
                    "relative_error":float(np.linalg.norm(result.x-true)/np.linalg.norm(true)),
                    "relative_residual":float(np.linalg.norm(b-A@result.x)/np.linalg.norm(b)),
                    "outer_iterations":result.metadata["outer_iterations"],
                    "vqls_calls":result.metadata["vqls_calls"],
                    "readout_calls":result.metadata["readout_calls"],
                    "state_preparations":result.metadata["measurement_totals"].get("state_preparations",0),
                    "seconds":perf_counter()-start,"residual_history":result.residual_history}
            records.append(record)
            print(family,c.mode,c.subspace,c.shots,c.noise,config["diffusivity"],seed,record["relative_error"],record["outer_iterations"],flush=True)
    # Fixed circuit isolates readout from optimization and PDE discretization.
    theta=np.array([.8,1.2,-.3,2.])
    truth=np.real(statevector(theta,2))
    readouts=[]
    for mode in ["shots","shadows"]:
        for p in [0.,.001,.01,.05]:
            rho=density_matrix(theta,2,p)
            for shots in [256,1024,4096,16384]:
                for seed in range(20):
                    direction,stats=readout_density(rho,mode,np.random.default_rng(seed),shots)
                    error=float(min(np.linalg.norm(direction-truth),np.linalg.norm(direction+truth)))
                    readouts.append({"mode":mode,"noise":p,"shots":shots,"seed":seed,
                                     "direction_error_vs_ideal":error,**stats})
    summary={"provenance":provenance(),"scope":"one implicit transport step, independent seeds; fixed-circuit readout experiment",
             "records":records,"readouts":readouts,"fixed_circuit_theta":theta.tolist()}
    with gzip.open(out/"study.json.gz","wt") as f:json.dump(summary,f,allow_nan=False)
    print("sensitivity saved",len(records),len(readouts),flush=True)


if __name__=="__main__":main()
