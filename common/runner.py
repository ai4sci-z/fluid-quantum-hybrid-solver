"""运行小网格基准，保存配置、流场、线性残差及物理核验指标。"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .problems import advection_diffusion, couette, couette_reference, cylinder
from .solvers import LinearSystem, residuals, solve


def relative_error(x, reference):
    denominator = float(np.linalg.norm(reference))
    return float(np.linalg.norm(x - reference) / denominator) if denominator > 0 else None


def experiment(config, backend="classical"):
    case = config["case"]
    steps = int(config.get("steps", 1))
    if steps < 1:
        raise ValueError("steps 必须为正整数。")
    if case == "couette":
        A, forcing, y = couette(config)
        state = np.zeros(y.size)
        arrays = {"y": y}
    elif case == "cylinder":
        system, reference, r, theta = cylinder(config)
        A, forcing, state = system.A, system.b, np.zeros_like(system.b)
        arrays = {"r": r, "theta": theta, "reference": reference}
        steps = 1
    elif case == "advection_diffusion":
        A, state, x, y, divergence = advection_diffusion(config)
        forcing = np.zeros_like(state)
        arrays = {"x": x, "y": y, "initial": state.copy(), "velocity_divergence": divergence}
    else:
        raise ValueError(f"未知算例 {case}")
    # 所有后端均与同一网格、同一时间离散的经典轨迹对比。
    classical = state.copy()
    fields, baselines, records = [state.copy()], [classical.copy()], []
    for step in range(1, steps + 1):
        b = forcing.copy() if case == "cylinder" else state + forcing
        system = LinearSystem(A, b, case, {"step": step})
        begin = perf_counter()
        result = solve(system, backend)
        elapsed = perf_counter() - begin
        state = result.x
        classical_b = forcing.copy() if case == "cylinder" else classical + forcing
        classical = np.linalg.solve(A, classical_b)
        absolute, relative = residuals(system, state)
        records.append({
            "step": step, "backend": result.backend,
            "absolute_residual": absolute, "relative_residual": relative,
            "relative_error_vs_classical": relative_error(state, classical),
            "residual_history": [float(v) for v in result.residual_history],
            "metadata": result.metadata, "solve_seconds": elapsed,
        })
        fields.append(state.copy())
        baselines.append(classical.copy())
    arrays.update(A=A, last_b=b, fields=np.array(fields), classical_fields=np.array(baselines))
    metrics = {"unknowns": state.size, "steps": steps, "matrix_storage": "dense",
               "nonzero_entries": int(np.count_nonzero(A)),
               "max_relative_residual": max(r["relative_residual"] or 0.0 for r in records),
               "final_relative_error_vs_classical": relative_error(state, classical),
               "symmetry_defect": float(np.linalg.norm(A - A.T) / np.linalg.norm(A))}
    if case == "couette":
        time = steps * float(config["dt"])
        arrays["time"] = np.arange(steps + 1) * float(config["dt"])
        arrays["reference"] = couette_reference(y, time, config)
        metrics["final_relative_error_vs_analytic"] = relative_error(state, arrays["reference"])
    elif case == "cylinder":
        metrics["relative_potential_error_vs_analytic"] = relative_error(state, reference)
    else:
        volume = float(config["length"])**2 / state.size
        masses = arrays["fields"].sum(axis=1) * volume
        variance = arrays["fields"].var(axis=1)
        arrays.update(mass=masses, variance=variance, time=np.arange(steps + 1) * float(config["dt"]))
        metrics.update(relative_mass_drift=float(np.max(np.abs(masses - masses[0])) / abs(masses[0])),
                       minimum_concentration=float(arrays["fields"].min()),
                       max_variance_increment=float(np.diff(variance).max()),
                       max_velocity_divergence=float(np.abs(divergence).max()))
    return arrays, metrics, records


def main(case_dir):
    case_dir = Path(case_dir)
    parser = argparse.ArgumentParser(description="运行流体算例的基准与统一线性求解接口")
    parser.add_argument("--config", type=Path, default=case_dir / "config.json")
    parser.add_argument("--solver", default="classical", help="classical 或外部适配函数 包名:函数名")
    parser.add_argument("--output", type=Path, help="新结果目录；已有目录不会覆盖")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    np.random.seed(int(config.get("seed", 0)))
    arrays, metrics, records = experiment(config, args.solver)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or case_dir / "结果" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    summary = {"stage": "classical_baseline" if args.solver == "classical" else "external_backend",
               "requested_solver": args.solver, "config": config, "metrics": metrics,
               "records": records, "environment": {"python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()},
               "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob("*.py")}}
    np.savez_compressed(output / "fields.npz", **arrays)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "metrics": metrics}, ensure_ascii=False, indent=2))

