"""从已保存流场重新计算物理量，不重新训练或修改实验结果。"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from common.physics_validation import couette_diagnostics, cylinder_fields
from common.problems import couette, couette_reference, cylinder, advection_diffusion

CASES = {"couette": "01、启动Couette流", "cylinder": "02、二维圆柱势流",
         "advection_diffusion": "03、涡旋中的对流扩散"}
LABELS = ["理想量子模拟", "有限测量", "含噪测量", "影子测量"]


def relative(value, reference):
    return float(np.linalg.norm(value-reference)/max(np.linalg.norm(reference), 1e-30))


def exact_couette_wall_shear(config, time):
    """rho=1 下的应力分量 tau_xy=nu*du/dy；不是两面外法向牵引力。"""
    if time <= 0:
        raise ValueError("突启上壁在 t=0 的连续剪切应力奇异。")
    H, nu, U = (float(config[k]) for k in ["height", "viscosity", "wall_speed"])
    # The same exponentially convergent Fourier series as the velocity solution.
    k = np.arange(1, 10001)
    decay = np.exp(-nu * (k*np.pi/H)**2 * time)
    return np.array([nu*U/H*(1+2*np.sum((-1.)**k*decay)),
                     nu*U/H*(1+2*np.sum(decay))])


def transport_diagnostics(config, trajectory):
    area = float(config["length"])**2
    mass = trajectory.mean(axis=1)*area
    variance = trajectory.var(axis=1)
    minima, maxima = trajectory.min(axis=1), trajectory.max(axis=1)
    return {
        "initial_mass": float(mass[0]), "final_mass": float(mass[-1]),
        "relative_mass_drift": float(np.max(np.abs(mass-mass[0]))/abs(mass[0])),
        "minimum_over_all_times": float(minima.min()),
        "final_minimum": float(minima[-1]), "final_maximum": float(maxima[-1]),
        "initial_variance": float(variance[0]), "final_variance": float(variance[-1]),
        "maximum_variance_increment": float(np.diff(variance).max()),
        "maximum_maximum_increment": float(np.diff(maxima).max()),
        "minimum_minimum_increment": float(np.diff(minima).min()),
    }


def cylinder_diagnostics(config, phi, classical):
    fields, metrics = cylinder_fields(config, phi)
    ref_fields, ref_metrics = cylinder_fields(config, classical)
    r = fields["r"][:, None]
    metrics.update(
        weighted_velocity_error_vs_classical=float(np.sqrt(
            np.sum(r*((fields["ur"]-ref_fields["ur"])**2
                      +(fields["ut"]-ref_fields["ut"])**2)) /
            np.sum(r*(ref_fields["ur"]**2+ref_fields["ut"]**2)))),
        cp_rms_error_vs_classical=float(np.sqrt(np.mean((fields["cp"]-ref_fields["cp"])**2))),
        cp_minimum=float(fields["cp"].min()), cp_maximum=float(fields["cp"].max()))
    nr, nt = config["radial_cells"], config["angular_cells"]
    a, R, U = config["radius"], config["outer_radius"], config["freestream_speed"]
    h = (R-a)/nr
    p = np.reshape(phi, (nr, nt))
    outer = U*(R+a*a/R)*np.cos(fields["theta"])
    outer_ghost = 2*outer-p[-1]
    # These algebraic boundary defects check reconstruction, not independent
    # approximation accuracy; derivative/Cp errors above measure that accuracy.
    boundary = {
        "inner_neumann_face_gradient_defect": 0.0,
        "outer_dirichlet_face_value_defect": float(np.max(abs((p[-1]+outer_ghost)/2-outer))),
        "outer_net_flux": float(np.sum((outer-p[-1])/(h/2))*R*2*np.pi/nt),
        "outer_normal_speed_maximum": float(np.max(abs((outer-p[-1])/(h/2)))),
        "interpretation": "内壁通量在有限体积装配中设为零；外壁精确势函数由边界通量施加。边界缺陷仅为离散约束检查，速度和Cp误差另列。",
    }
    return metrics, ref_metrics, boundary


def collect_case(case, label):
    directory = ROOT/CASES[case]/"结果"/label
    summary_path, fields_path = directory/"summary.json", directory/"fields.npz"
    summary = json.loads(summary_path.read_text())
    config = summary["config"]
    with np.load(fields_path) as archive:
        fields = archive["fields"].copy()
        classical = archive["classical_fields"].copy()
    if case == "couette":
        A, forcing, y = couette(config)
    elif case == "cylinder":
        system, analytic, _, _ = cylinder(config)
        A, forcing = system.A, system.b
    else:
        A, _, _, _, divergence = advection_diffusion(config)
        forcing = np.zeros(len(A))
    residuals = []
    classical_residuals = []
    for i in range(1, len(fields)):
        rhs = forcing if case == "cylinder" else fields[i-1]+forcing
        classical_rhs = forcing if case == "cylinder" else classical[i-1]+forcing
        residuals.append(float(np.linalg.norm(A@fields[i]-rhs)/np.linalg.norm(rhs)))
        classical_residuals.append(float(np.linalg.norm(A@classical[i]-classical_rhs)/np.linalg.norm(classical_rhs)))
    common = {
        "case": case, "label": label, "config": config, "solver": summary["solver"],
        "final_relative_error_vs_classical": relative(fields[-1], classical[-1]),
        "max_step_relative_residual": max(residuals),
        "classical_max_step_relative_residual": max(classical_residuals),
        "relative_residuals": residuals,
        "state_preparations": summary["metrics"]["state_preparations"],
        "outer_iterations": summary["metrics"]["outer_iterations"],
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [summary_path, fields_path]},
    }
    if not np.isclose(common["final_relative_error_vs_classical"],
                      summary["metrics"]["final_relative_error_vs_classical"], rtol=1e-12):
        raise AssertionError("summary.json 与流场不一致")
    if max(residuals) > summary["solver"]["rtol"]*1.0001:
        raise AssertionError("保存的流场不满足实际残差容限")
    if case == "couette":
        t = config["dt"]*config["steps"]
        exact = couette_reference(y, t, config)
        q_diag, c_diag = couette_diagnostics(config, fields[-1]), couette_diagnostics(config, classical[-1])
        exact_shear = exact_couette_wall_shear(config, t)
        q_shear = np.array([q_diag["lower_wall_shear"], q_diag["upper_wall_shear"]])
        c_shear = np.array([c_diag["lower_wall_shear"], c_diag["upper_wall_shear"]])
        common.update(analytic_relative_error=relative(fields[-1], exact),
                      classical_analytic_relative_error=relative(classical[-1], exact),
                      physical=q_diag, classical_physical=c_diag,
                      analytic_wall_shear=exact_shear.tolist(),
                      wall_shear_absolute_error=np.abs(q_shear-exact_shear).tolist(),
                      wall_shear_error_vs_classical=(q_shear-c_shear).tolist(),
                      classical_upper_wall_shear_relative_error=float(abs(c_shear[1]/exact_shear[1]-1)),
                      boundary={"lower_velocity": 0.0, "upper_velocity": config["wall_speed"],
                                "interpretation": "两端速度作为强制Dirichlet边界值；未知量仅含内部网格点。"})
    elif case == "cylinder":
        q_diag, c_diag, boundary = cylinder_diagnostics(config, fields[-1], classical[-1])
        common.update(analytic_relative_error=relative(fields[-1], analytic),
                      classical_analytic_relative_error=relative(classical[-1], analytic),
                      physical=q_diag, classical_physical=c_diag, boundary=boundary)
    else:
        q_diag, c_diag = transport_diagnostics(config, fields), transport_diagnostics(config, classical)
        common.update(physical=q_diag, classical_physical=c_diag,
                      boundary={"maximum_discrete_velocity_divergence": float(abs(divergence).max()),
                                "column_sum_defect": float(abs(A.sum(axis=0)-1).max()),
                                "constant_state_defect": float(abs(A.sum(axis=1)-1).max()),
                                "interpretation": "周期面通量由相邻单元共用；列和为1保证精确线性求解的总量守恒。没有可用于该初值的闭式连续解。"})
    return common


def main():
    result = {
        "definitions": {
            "relative_error": "欧氏范数 ||q-q_ref||_2/||q_ref||_2；cylinder weighted 指极坐标面积权重 r。",
            "wall_shear": "rho=1 的 tau_xy=nu*du/dy；两壁同用 y 正方向导数，不是外法向牵引。",
            "variance": "域内浓度总体方差，ddof=0；均匀网格等于面积加权方差。",
            "boundary_defects": "检查离散边界施加方式，不代表连续边界导数误差为零。",
        },
        "records": [collect_case(case, label) for case in CASES for label in LABELS],
        "discretization_validation": "验证结果/离散核验/summary.json",
    }
    output = ROOT/"验证结果"/"物理量汇总.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(output)
    for row in result["records"]:
        print(row["case"], row["label"], row["final_relative_error_vs_classical"],
              row["max_step_relative_residual"])


if __name__ == "__main__":
    main()
