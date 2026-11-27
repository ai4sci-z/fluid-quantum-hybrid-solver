"""流体方程的直接稀疏装配；默认转为稠密矩阵以兼容小网格入口。"""

import numpy as np
from scipy import sparse

from .solvers import LinearSystem


def couette(config, *, sparse_output=False):
    """隐式黏性扩散；sparse_output=True 保持 CSR 存储。"""
    n = int(config["interior_points"])
    height, nu = float(config["height"]), float(config["viscosity"])
    dt, speed = float(config["dt"]), float(config["wall_speed"])
    if n < 2 or min(height, nu, dt) <= 0:
        raise ValueError("Couette 网格至少含两个内点，H、nu、dt 必须为正。")
    dy = height / (n + 1)
    y = dy * np.arange(1, n + 1)
    ratio = nu * dt / dy**2
    A = sparse.diags((np.full(n - 1, -ratio), np.full(n, 1 + 2 * ratio),
                      np.full(n - 1, -ratio)), (-1, 0, 1), format="csr")
    forcing = np.zeros(n)
    forcing[-1] = ratio * speed
    return A if sparse_output else A.toarray(), forcing, y


def couette_reference(y, time, config, terms=1000):
    """零初速、上壁突启的连续方程解析级数；返回内点速度。"""
    if time == 0:
        return np.zeros_like(y)
    height, nu, speed = (float(config[k]) for k in ["height", "viscosity", "wall_speed"])
    k = np.arange(1, terms + 1, dtype=float)
    coefficients = 2 * speed * (-1.0)**k / (k * np.pi)
    coefficients *= np.exp(-nu * (k * np.pi / height)**2 * time)
    return speed * y / height + coefficients @ np.sin(np.outer(k * np.pi / height, y))


def cylinder(config, *, sparse_output=False):
    """环域单元中心有限体积；负 Laplace 的积分形式，内壁零通量。"""
    nr, nt = int(config["radial_cells"]), int(config["angular_cells"])
    radius, outer = float(config["radius"]), float(config["outer_radius"])
    speed = float(config["freestream_speed"])
    if nr < 2 or nt < 4 or not 0 < radius < outer:
        raise ValueError("需要 nr>=2、nt>=4、0<内半径<外半径。")
    dr, dtheta = (outer - radius) / nr, 2 * np.pi / nt
    r = radius + (np.arange(nr) + 0.5) * dr
    theta = (np.arange(nt) + 0.5) * dtheta
    data, indices, indptr = [], [], [0]
    b = np.zeros(nr * nt)
    for i in range(nr):
        for j in range(nt):
            row = i * nt + j
            entries = {row: 0.0}
            angular = dr / (r[i] * dtheta)
            for neighbor in [(j - 1) % nt, (j + 1) % nt]:
                entries[row] += angular
                entries[i * nt + neighbor] = -angular
            if i > 0:
                weight = (radius + i * dr) * dtheta / dr
                entries[row] += weight
                entries[row - nt] = -weight
            if i < nr - 1:
                weight = (radius + (i + 1) * dr) * dtheta / dr
                entries[row] += weight
                entries[row + nt] = -weight
            else:
                # 外边界与最后一层中心相距 dr/2。
                weight = outer * dtheta / (dr / 2)
                boundary = speed * (outer + radius**2 / outer) * np.cos(theta[j])
                entries[row] += weight
                b[row] += weight * boundary
            for col in sorted(entries):
                indices.append(col)
                data.append(entries[col])
            indptr.append(len(data))
    A = sparse.csr_matrix((data, indices, indptr), shape=(nr * nt, nr * nt))
    reference = speed * (r[:, None] + radius**2 / r[:, None]) * np.cos(theta[None, :])
    system = LinearSystem(A if sparse_output else A.toarray(), b, "cylinder", {"boundary": "inner Neumann, outer exact Dirichlet"})
    return system, reference.ravel(), r, theta


def advection_diffusion(config, *, sparse_output=False):
    """周期方域；保守迎风对流、中心扩散和后向 Euler。"""
    nx, ny = int(config["nx"]), int(config["ny"])
    length = float(config["length"])
    dt, diffusivity = float(config["dt"]), float(config["diffusivity"])
    amplitude, sigma = float(config["velocity_scale"]), float(config["blob_width"])
    if min(nx, ny) < 3 or min(length, dt, sigma) <= 0 or diffusivity < 0:
        raise ValueError("网格至少为 3×3，L、dt、宽度为正，扩散系数非负。")
    dx, dy = length / nx, length / ny
    x, y = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy
    xv, yv = np.arange(nx) * dx, np.arange(ny) * dy
    # 同一顶点流函数生成面速度，离散散度因交叉差分抵消而为零。
    psi = amplitude * length / (2 * np.pi) * np.sin(2 * np.pi * yv[:, None] / length)
    psi = psi * np.sin(2 * np.pi * xv[None, :] / length)
    u_faces = (np.roll(psi, -1, axis=0) - psi) / dy
    v_faces = -(np.roll(psi, -1, axis=1) - psi) / dx
    divergence = (np.roll(u_faces, -1, axis=1) - u_faces) / dx
    divergence += (np.roll(v_faces, -1, axis=0) - v_faces) / dy
    data, indices, indptr = [], [], [0]
    for j in range(ny):
        for i in range(nx):
            row = j * nx + i
            convection, diffusion = {row: 0.0}, {row: 0.0}
            # 每个面通量使用同一迎风值，两侧单元符号相反。
            for speed, sign, left, right, spacing in [
                (u_faces[j, (i + 1) % nx], 1, row, j * nx + (i + 1) % nx, dx),
                (u_faces[j, i], -1, j * nx + (i - 1) % nx, row, dx),
                (v_faces[(j + 1) % ny, i], 1, row, ((j + 1) % ny) * nx + i, dy),
                (v_faces[j, i], -1, ((j - 1) % ny) * nx + i, row, dy),
            ]:
                col = left if speed >= 0 else right
                convection[col] = convection.get(col, 0.0) + sign * speed / spacing
            for neighbor, spacing in [
                (j * nx + (i + 1) % nx, dx), (j * nx + (i - 1) % nx, dx),
                (((j + 1) % ny) * nx + i, dy), (((j - 1) % ny) * nx + i, dy),
            ]:
                diffusion[neighbor] = diffusion.get(neighbor, 0.0) + 1 / spacing**2
                diffusion[row] -= 1 / spacing**2
            # 分别累加对流与扩散后再组合，保留原离散的运算顺序。
            for col in sorted(convection.keys() | diffusion.keys()):
                value = ((1.0 if col == row else 0.0) + dt * convection.get(col, 0.0)
                         - dt * diffusivity * diffusion.get(col, 0.0))
                if value != 0.0:
                    indices.append(col)
                    data.append(value)
            indptr.append(len(data))
    X, Y = np.meshgrid(x, y)
    center_x, center_y = float(config["center_x"]), float(config["center_y"])
    distance_x = (X - center_x + length / 2) % length - length / 2
    distance_y = (Y - center_y + length / 2) % length - length / 2
    initial = np.exp(-(distance_x**2 + distance_y**2) / (2 * sigma**2)).ravel()
    A = sparse.csr_matrix((data, indices, indptr), shape=(nx * ny, nx * ny))
    return A if sparse_output else A.toarray(), initial, x, y, divergence
