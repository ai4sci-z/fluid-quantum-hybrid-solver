"""Poiseuille training-budget study and separately labelled ansatz diagnostic.

The diagnostic fits the analytic state using classical least_squares. Its angles
are NEVER supplied to VQLS, refinement, or any application experiment.
"""
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import least_squares
from common.qls import QLSConfig, QuantumLinearSolver
from common.quantum import statevector
from experiments.run_study import provenance


def problem(n):
    dy = 1 / (n + 1)
    y = np.arange(1, n + 1) * dy
    A = (2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) * .01/dy**2
    b = np.full(n, .001)
    exact = .05*y*(1-y)
    assert np.linalg.norm(A@exact-b)/np.linalg.norm(b) < 1e-12
    return A, b, exact


def metrics(A, b, exact, direction):
    z = A @ direction
    alpha = float(b @ z / (z @ z))
    x = alpha*direction
    return {"relative_residual": float(np.linalg.norm(b-A@x)/np.linalg.norm(b)),
            "relative_solution_error": float(np.linalg.norm(x-exact)/np.linalg.norm(exact)),
            "signed_amplitude": alpha}


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    records = {"single_vqls": [], "iterative_vqls": [], "ansatz_diagnostic": []}
    seeds = [101, 202, 303]
    budgets = [100, 500, 2000]
    for n in [4, 8, 16]:
        A, b, exact = problem(n)
        for seed in seeds:
            for budget in budgets:
                config = QLSConfig(mode="exact", seed=seed, training_steps=budget)
                solver = QuantumLinearSolver(config)
                started = perf_counter()
                direction, record = solver.vqls(A, b)
                item = {"n": n, "seed": seed, "budget": budget,
                        "config": asdict(config), "seconds": perf_counter()-started,
                        **metrics(A,b,exact,direction), "training": record}
                records["single_vqls"].append(item)
                print("single", n, seed, budget, item["relative_residual"],
                      item["relative_solution_error"], flush=True)
        # A controlled residual-refinement follow-up with the same initial RNG.
        # Two budgets suffice here; the 2000-step comparison above is single VQLS.
        if n in [8,16]:
            for budget in [100, 500]:
                config = QLSConfig(mode="exact",seed=101,training_steps=budget,
                                   max_refinements=12,inner_rtol=1e-7)
                solver = QuantumLinearSolver(config)
                started = perf_counter()
                x, record = solver.iterative(A,b,rtol=1e-7)
                item = {"n":n,"seed":101,"budget":budget,"config":asdict(config),
                        "seconds":perf_counter()-started,
                        "relative_residual":float(np.linalg.norm(b-A@x)/np.linalg.norm(b)),
                        "relative_solution_error":float(np.linalg.norm(x-exact)/np.linalg.norm(exact)),
                        "refinement":record,"training":solver.training_records}
                records["iterative_vqls"].append(item)
                print("iterative",n,budget,item["relative_residual"],
                      item["relative_solution_error"],flush=True)
        q = int(np.log2(n))
        target = exact / np.linalg.norm(exact)
        trials = []
        rng = np.random.default_rng(6100+n)
        for trial in range(12):
            theta0 = rng.uniform(0,2*np.pi,2*q)
            fit = least_squares(lambda t: statevector(t,q).real-target,theta0,
                                max_nfev=500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
            psi = statevector(fit.x,q).real
            trials.append({"trial":trial,"nfev":int(fit.nfev),"success":bool(fit.success),
                           "state_l2_error":float(np.linalg.norm(psi-target)),
                           "theta":fit.x.tolist(),**metrics(A,b,exact,psi)})
        diagnostic = {"n":n,"starts":12,"max_nfev_per_start":500,
                      "purpose":"Classical target-state fitting only: never used by the solver or application runs",
                      "interpretation":"Best found fit is not a certified lower bound on ansatz expressivity",
                      "best_state_l2_error":min(t["state_l2_error"] for t in trials),
                      "trials":trials}
        records["ansatz_diagnostic"].append(diagnostic)
        print("ansatz_diagnostic",n,diagnostic["best_state_l2_error"],flush=True)
        with gzip.open(output/"study.json.gz","wt",encoding="utf-8") as f:
            json.dump(records,f,ensure_ascii=False,allow_nan=False)
    (output/"provenance.json").write_text(json.dumps(provenance(),ensure_ascii=False,indent=2)+"\n")
    (output/"README.md").write_text("""# Poiseuille 优化预算研究

本目录记录精确态读出下的训练预算对照。离散矩阵为一维中心差分 Poiseuille 算子，解析解在该网格上也是离散精确解。

- 单次 VQLS：4、8、16 维，固定种子 101、202、303，训练上限 100、500、2000 步；初始候选数和学习率保持不变。
- Iterative-QLS：8、16 维，种子 101，每次 VQLS 的训练上限为 100 或 500 步，均最多修正 12 次。
- 表达能力诊断：仅用经典 least_squares 将同一线路直接拟合到已知归一化解析解，每个维数 12 个随机初值。这个实验使用了答案，只用于辨别表示能力与原始 VQLS 优化效果，所得角度从未输入求解器或三组流体实验。最优拟合结果也不是表达误差下界的证明。

`study.json.gz` 保留全部训练历史、停止原因、参数与误差；复跑命令为 `python experiments/optimization_check.py --output <尚不存在的目录>`。
""",encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"验证结果"/"优化预算研究")
    run(parser.parse_args().output)
