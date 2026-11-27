"""经典基准、论文量子求解流程与外部适配函数的统一入口。"""

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import numpy as np
from scipy import sparse


@dataclass
class LinearSystem:
    A: Any
    b: np.ndarray
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if np.iscomplexobj(self.A.data if sparse.issparse(self.A) else self.A) or np.iscomplexobj(self.b):
            raise ValueError("当前接口仅接收实值系统；复数问题需要显式转换。")
        self.A = self.A.astype(float).tocsr() if sparse.issparse(self.A) else np.asarray(self.A, dtype=float)
        self.b = np.asarray(self.b, dtype=float)
        if self.b.ndim != 1 or self.A.shape != (self.b.size, self.b.size):
            raise ValueError("A 必须是与一维 b 对应的方阵。")
        values = self.A.data if sparse.issparse(self.A) else self.A
        if not self.b.size or not np.isfinite(values).all() or not np.isfinite(self.b).all():
            raise ValueError("线性系统必须非空且不含非有限数值。")


@dataclass
class SolveResult:
    x: np.ndarray
    backend: str
    residual_history: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def residuals(system: LinearSystem, x: np.ndarray) -> tuple[float, float | None]:
    absolute = float(np.linalg.norm(system.b - system.A @ x))
    scale = float(np.linalg.norm(system.b))
    return absolute, absolute / scale if scale > 0 else None


def solve(system: LinearSystem, backend: str = "classical") -> SolveResult:
    """插件函数签名为 function(system: LinearSystem) -> SolveResult。"""
    if backend == "classical":
        if sparse.issparse(system.A):
            from scipy.sparse.linalg import spsolve
            x = spsolve(system.A, system.b)
            name = "scipy.sparse.linalg.spsolve"
        else:
            x = np.linalg.solve(system.A, system.b)
            name = "numpy.linalg.solve"
        absolute, _ = residuals(system, x)
        return SolveResult(x, name, [absolute], {"quantum": False})
    if backend in {"vqls", "iterative_qls", "subspace_qls"}:
        # 延迟导入，避免数据类型与求解实现之间的循环依赖。
        from .qls import QuantumLinearSolver, solve_direct
        result = (QuantumLinearSolver().solve(system) if backend == "subspace_qls"
                  else solve_direct(system, backend))
    else:
        if ":" not in backend:
            raise ValueError("求解器应为 classical、vqls、iterative_qls、subspace_qls 或 包名:函数名。")
        module, function = backend.split(":", 1)
        result = getattr(import_module(module), function)(system)
    if not isinstance(result, SolveResult):
        raise TypeError("外部求解器必须返回 common.solvers.SolveResult。")
    if np.iscomplexobj(result.x):
        raise ValueError("实值接口收到复数解。")
    result.x = np.asarray(result.x, dtype=float)
    if result.x.shape != system.b.shape or not np.isfinite(result.x).all():
        raise ValueError("求解器输出尺寸不符或包含非有限数值。")
    if not result.backend:
        raise ValueError("必须标明实际使用的后端。")
    return result
