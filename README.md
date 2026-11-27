# 流体力学问题的混合量子—经典线性求解

本项目将一套 VQLS、Iterative-QLS 与 Krylov 子空间相结合的混合求解流程，应用于三个离散流体问题：启动 Couette 流、二维圆柱势流，以及给定涡旋中的被动标量对流扩散。仓库保存求解器实现、测试、算例配置、报告和汇报材料。完整实验数据、逐步日志、图表和 LaTeX 源文件见 [Release](https://github.com/ai4sci-z/fluid-quantum-hybrid-solver/releases)。

## 方法

流体方程先在经典端离散为线性系统。经典 Krylov 子空间方法构造低维投影方程；VQLS 产生近似解方向，Iterative-QLS 根据残差逐步修正，再将结果映射回完整流场并检查原系统残差。量子线路通过 NumPy 在经典计算机上模拟，没有调用量子硬件。

主设置的投影子空间维数上限为 4，即单个量子子问题最多使用 2 个数据比特。这些计算验证了数值流程与误差边界，不构成量子加速证据。

## 完整数据

复算已保存结果或重新生成图表前，请从 Release 下载 `fluid-quantum-hybrid-solver-data.zip` 并解压到仓库根目录。它包含完整数据及报告图源，不覆盖求解器代码。

## 目录

- `common/`：量子线路、VQLS、残差精化、Krylov 求解器和流体模型。
- `01、启动Couette流/`、`02、二维圆柱势流/`、`03、涡旋中的对流扩散/`：问题参数、入口程序和实验结果。
- `experiments/`：主实验、网格加密、参数研究、GMRES 对照、图表与验证脚本。
- `tests/`：单元与数值性质测试。
- `图表/`：实验图表及其可编辑矢量版本。
- `验证结果/`：规模研究、误差和资源数据。
- `程序报告.pdf`、`报告源文件/`：应用报告及 LaTeX 源文件。
- `汇报材料/`：演示文稿、讲稿和图表素材。

## 环境与测试

使用 Python 3.12 创建环境并安装依赖：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s tests -v
```

快速运行三个算例：

```bash
.venv/bin/python '01、启动Couette流/run.py'
.venv/bin/python '02、二维圆柱势流/run.py'
.venv/bin/python '03、涡旋中的对流扩散/run.py'
```

完整实验复跑与参数见各脚本的 `--help`、问题目录中的 `config.json` 及 `算法与求解器复现范围.md`。

## 结果范围

规模研究包含 35 组计算、434 个线性系统；其中 32 组完整轨迹达到设定容差。细网格圆柱势流有未收敛记录，原始失败状态单独保留并在报告中说明。对照实验比较了相同子空间上限和残差容差下的经典 GMRES，并额外给出较大重启和预条件设置的经典参照。

结果来自经典端的门级量子线路模拟和经典流体计算。报告讨论了离散误差、求解误差、测量预算及成本；没有使用真机，也没有据此声称量子优势。

## 参考

算法框架依据 Z. Y. Chen et al., “Enabling large-scale and high-precision fluid simulations on near-term quantum computers,” *Computer Methods in Applied Mechanics and Engineering*, 432 (2024), 117428. DOI: [10.1016/j.cma.2024.117428](https://doi.org/10.1016/j.cma.2024.117428).
