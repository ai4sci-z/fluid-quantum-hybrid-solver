"""Match saved hybrid solves with classical GMRES on exactly the same A and b.

No quantum experiment is rerun. The mechanism control changes only the small
projected solve. Separate SciPy controls illustrate less constrained classical
methods on the first ideal-trajectory system of each application.
"""
import argparse
import csv
from dataclasses import asdict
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
import scipy
from scipy.sparse.linalg import LinearOperator, cg, gmres, spilu, spsolve

from common.classical_krylov import ClassicalKrylovSolver
from common.qls import QLSConfig
from common.solvers import LinearSystem
from experiments.run_study import build, CASES

MODES = ["理想量子模拟", "有限测量", "含噪测量", "影子测量"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(x, reference):
    return float(np.linalg.norm(x-reference) / max(np.linalg.norm(reference), 1e-300))


def cycles(metadata, normb):
    result = []
    for inner in metadata["inner"]:
        actual = inner["actual_residual"]
        small = inner["residual_history"][-1]
        tail = inner["qr_tail"]
        result.append({
            "cycle": inner["restart"]+1,
            "dimension": inner["subspace_dimension"],
            "actual_relative_residual": actual/normb,
            "projected_relative_residual": small/normb,
            "same_subspace_optimal_relative_residual": tail/normb,
            "projected_residual_squared_fraction": small**2/max(actual**2, 1e-300),
            "residual_identity_relative_discrepancy": abs(actual-np.hypot(tail, small))/max(actual, 1e-300),
            "projected_condition": inner["triangular_condition"],
        })
    return result


def classical_references(case, A, b, rtol, atol):
    """Representative first RHS only; setup and solve time have separate scopes."""
    targets = [("scipy_gmres4", 4, False), ("scipy_gmres20", 20, False),
               ("scipy_ilu_gmres20", 20, True)]
    if case in {"couette", "cylinder"}:
        targets.append(("scipy_cg", None, False))
    truth = spsolve(A, b)
    rows = []
    for name, restart, preconditioned in targets:
        setup_begin = perf_counter()
        ilu = spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10) if preconditioned else None
        setup_seconds = perf_counter()-setup_begin if ilu is not None else 0.
        timings = []
        trials = []
        for repeat in range(6):
            counts = {"matrix_vector_products": 0, "preconditioner_applications": 0}
            history = []
            def matvec(x):
                counts["matrix_vector_products"] += 1
                return A @ x
            operator = LinearOperator(A.shape, matvec=matvec, dtype=float)
            def precondition(x):
                counts["preconditioner_applications"] += 1
                return ilu.solve(x)
            M = LinearOperator(A.shape, matvec=precondition, dtype=float) if ilu is not None else None
            start = perf_counter()
            if name == "scipy_cg":
                # Callback records iteration count; residual checks are outside timed solver work.
                x, info = cg(operator, b, x0=np.zeros_like(b), rtol=rtol, atol=atol,
                             maxiter=10000, callback=lambda xk: history.append(None))
            else:
                x, info = gmres(operator, b, x0=np.zeros_like(b), restart=restart,
                                rtol=rtol, atol=atol, maxiter=10000, M=M,
                                callback=lambda v: history.append(float(v)), callback_type="pr_norm")
            elapsed = perf_counter()-start
            residual = float(np.linalg.norm(b-A@x)/np.linalg.norm(b))
            if info != 0 or np.linalg.norm(b-A@x) > max(atol, rtol*np.linalg.norm(b))*(1+1e-7):
                raise RuntimeError((case, name, info, residual))
            if repeat:  # First run warms the linear algebra path.
                timings.append(elapsed)
                trials.append({**counts, "iterations": len(history), "relative_residual": residual,
                               "relative_error_vs_direct": relative(x, truth)})
        row = {"case": case, "rhs": "first system of saved ideal trajectory", "method": name,
               "restart": restart, "rtol": rtol, "atol": atol, "unknowns": len(b),
               "setup_seconds": setup_seconds, "solve_seconds_median": float(np.median(timings)),
               "solve_seconds_min": min(timings), "solve_seconds_max": max(timings),
               "timed_repeats": len(timings), **trials[-1]}
        if ilu is not None:
            row.update(ilu_drop_tol=1e-4, ilu_fill_factor=10, factor_nnz=ilu.L.nnz+ilu.U.nnz)
        rows.append(row)
    return rows


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    records, aggregates, references = [], [], []
    inputs = {}
    for case, directory in CASES.items():
        casepath = ROOT/directory
        physical = json.loads((casepath/"config.json").read_text())
        A, forcing, _, _ = build(case, physical)
        inputs[str((casepath/"config.json").relative_to(ROOT))] = digest(casepath/"config.json")
        for mode in MODES:
            path = casepath/"结果"/mode
            for name in ["fields.npz", "summary.json", "solver_log.json.gz"]:
                inputs[str((path/name).relative_to(ROOT))] = digest(path/name)
            fields = np.load(path/"fields.npz")["fields"]
            summary = json.loads((path/"summary.json").read_text())
            cfg = QLSConfig(**{k: v for k, v in summary["solver"].items()
                               if k in QLSConfig.__dataclass_fields__})
            with gzip.open(path/"solver_log.json.gz", "rt") as stream:
                logs = json.load(stream)
            group = []
            for idx, log in enumerate(logs):
                b = forcing if case == "cylinder" else fields[idx]+forcing
                normb = float(np.linalg.norm(b))
                start = perf_counter()
                classical = ClassicalKrylovSolver(cfg).solve(LinearSystem(A, b, case))
                classical_seconds = perf_counter()-start
                qmeta, cmeta = log["metadata"], classical.metadata
                qres = float(np.linalg.norm(b-A@fields[idx+1])/normb)
                cres = float(np.linalg.norm(b-A@classical.x)/normb)
                target = max(cfg.atol, cfg.rtol*normb)
                if not cmeta["converged"] or not qmeta["converged"]:
                    raise RuntimeError((case, mode, idx, "nonconvergence"))
                if max(qres, cres)*normb > target*(1+1e-6):
                    raise RuntimeError((case, mode, idx, qres, cres))
                qcycles, ccycles = cycles(qmeta, normb), cycles(cmeta, normb)
                qdim = sum(z["dimension"] for z in qcycles)
                cdim = sum(z["dimension"] for z in ccycles)
                record = {"case": case, "mode": mode, "step": idx+1, "unknowns": len(b),
                          "rhs_norm": normb, "subspace": cfg.subspace,
                          "rtol": cfg.rtol, "atol": cfg.atol,
                          "quantum_cycles": qmeta["outer_iterations"],
                          "classical_cycles": cmeta["outer_iterations"],
                          "quantum_arnoldi_matvecs": qdim, "classical_arnoldi_matvecs": cdim,
                          "quantum_residual_matvecs": qmeta["outer_iterations"],
                          "classical_residual_matvecs": cmeta["outer_iterations"],
                          "quantum_relative_residual": qres, "classical_relative_residual": cres,
                          "classical_local_solve_seconds": classical_seconds,
                          "vqls_calls": qmeta["vqls_calls"], "readout_calls": qmeta["readout_calls"],
                          "state_preparations": qmeta["measurement_totals"].get("state_preparations", 0),
                          "quantum_residual_history": [float(v/normb) for v in log["residual"]],
                          "classical_residual_history": [float(v/normb) for v in classical.residual_history],
                          "quantum_outer": qcycles, "classical_outer": ccycles}
                records.append(record)
                group.append(record)
                if mode == MODES[0] and idx == 0:
                    references.extend(classical_references(case, A, b, cfg.rtol, cfg.atol))
            aggregate = {"case": case, "mode": mode, "systems": len(group)}
            for key in ["quantum_cycles", "classical_cycles", "quantum_arnoldi_matvecs",
                        "classical_arnoldi_matvecs", "quantum_residual_matvecs", "classical_residual_matvecs",
                        "vqls_calls", "readout_calls", "state_preparations"]:
                aggregate[key] = sum(v[key] for v in group)
            aggregate.update(
                quantum_more_cycles=sum(v["quantum_cycles"] > v["classical_cycles"] for v in group),
                quantum_equal_cycles=sum(v["quantum_cycles"] == v["classical_cycles"] for v in group),
                quantum_fewer_cycles=sum(v["quantum_cycles"] < v["classical_cycles"] for v in group),
                max_classical_relative_residual=max(v["classical_relative_residual"] for v in group),
                max_quantum_relative_residual=max(v["quantum_relative_residual"] for v in group),
                max_residual_identity_discrepancy=max(c["residual_identity_relative_discrepancy"]
                                                     for v in group for c in v["quantum_outer"]))
            aggregates.append(aggregate)
            print(json.dumps(aggregate, ensure_ascii=False), flush=True)
    sources = [ROOT/"common"/name for name in ["classical_krylov.py", "qls.py", "problems.py"]]
    sources += [Path(__file__), ROOT/"experiments/run_study.py"]
    result = {
        "scope": "Same A and b at each saved hybrid time step; only the projected solve is replaced. No quantum rerun.",
        "cycle_definition": "Includes the first Arnoldi block; counts outer cycles, not cycles minus one.",
        "timing_scope": "Current local classical CPU timings only. No quantum hardware timing or speedup ratio.",
        "limitations": "Fixed-subspace exact solve minimizes current residual, but later restarted subspaces differ. Isolated lower cycle counts do not prove quantum speedup. SciPy controls use only the first ideal-trajectory RHS per case.",
        "provenance": {"python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__, "platform": platform.platform(),
                       "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
                       "input_sha256": inputs},
        "aggregates": aggregates, "classical_references": references, "records": records,
    }
    (output/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    for name, rows in [("summary.csv", aggregates), ("classical_references.csv", references)]:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (output/name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    (output/"README.md").write_text(
        "# 经典 GMRES 对照\n\n"
        "`comparison.json` 保存 244 个相同矩阵、相同右端的匹配求解，以及每个外层周期的残差。"
        "瞬态问题的右端取相应已保存混合轨迹的上一时刻，故这里比较单次线性系统求解，"
        "不是另行推进一条经典 GMRES 流体轨迹。`summary.csv` 为 12 组汇总。\n\n"
        "经典控制直接继承混合求解器的 Arnoldi、二次正交化、QR、零初值及停止逻辑，"
        "仅用 NumPy 线性求解替换低维 Iterative-QLS。子空间上限 4，原系统相对容差 10⁻⁶、"
        "绝对容差 10⁻¹²。周期数包含第一次 Arnoldi 过程；矩阵向量乘分别记录 Arnoldi 与真实残差重算，"
        "不包含结果核验时额外调用。量子线路求值、训练和态制备沿用原始日志。\n\n"
        "固定同一个 Krylov 子空间时，精确小系统解给出最小残差。近似小系统解会改变下次重启的"
        "方向，因此不能把该最优性推广成总周期数的逐次排序。日志还保存当前基上的最小可能残差"
        "与实际残差，用于区分内层不精确和子空间截断的贡献。\n\n"
        "`classical_references.csv` 另列三个问题各自理想轨迹第一个系统的 SciPy GMRES(4)、"
        "GMRES(20)、ILU-GMRES(20)，对称正定问题另列 CG。ILU 使用 drop_tol=10⁻⁴、"
        "fill_factor=10，因子构造时间单列；求解时间为预热一次后五次本机 CPU 测量的中位数。"
        "这组参照只覆盖三个代表右端，不与整条量子轨迹的资源总数直接相比。不同实现的停止检查"
        "频率不同，SciPy 迭代数不能代替机制对照中的外层周期数。\n\n"
        "全部数据为数值模拟及经典计算。模拟器耗时不是量子硬件运行时间，态制备量也不能直接"
        "换算为用时。结果用于解释当前实现的成本，不据此主张量子加速。\n\n"
        "复算：在项目根目录运行 `.venv/bin/python experiments/compare_gmres.py --output 新目录`。"
        "输出目录须不存在；脚本不覆盖原始量子记录。\n")
    print(json.dumps({"output": str(output), "matched_systems": len(records),
                      "groups": len(aggregates), "classical_reference_rows": len(references)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"验证结果/GMRES对照")
    args = parser.parse_args()
    run(args.output.resolve())


if __name__ == "__main__":
    main()
