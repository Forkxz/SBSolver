# Jupyter 使用示例

这些 Notebook 使用中文讲解，均可独立从头执行，默认只使用 CPU，不需要 GPU、
D-Wave 云账号或 Jij 云服务。示例解决小规模问题，方便用穷举核对转换和解的质量；
穷举不是大规模问题的求解方案。

## 安装和启动

在仓库根目录执行，使用 Python 3.11 或 3.12：

```bash
python -m venv .venv-examples
source .venv-examples/bin/activate
python -m pip install -e . -r example/requirements.txt
python -m ipykernel install --sys-prefix --name sbsolver-examples \
  --display-name "Python (sbsolver examples)"
python -m jupyterlab example/
```

在 Jupyter 或 VS Code 中选择 **Python (sbsolver examples)** 内核。
Notebook 不会自动安装软件，也不修改 `sys.path`，因此从仓库根目录或
`example/` 启动都可以。第一次求解需要 Numba JIT 编译，可能比后续执行慢。
Notebook 内核元数据使用通用 `python3`；若打开后选中了其他环境，请切换内核。

建议使用上述独立环境，不要把 JijModeling/OMMX 安装到共享的模型训练环境中：
OMMX 2.9 依赖 `protobuf<7`，可能与其他软件冲突。这些依赖仅用于示例，
不加入本项目的核心依赖。只运行入门示例时，可仅安装本项目、JupyterLab 和 ipykernel。

## 阅读顺序

1. [01_quickstart.ipynb](01_quickstart.ipynb)：Ising、QUBO、稀疏 CPU、
   批量轨迹、算法切换、早停和可复现回执。
2. [02_pyqubo_maxcut.ipynb](02_pyqubo_maxcut.ipynb)：PyQUBO 建立带平衡约束的
   Max-Cut 模型，导出 QUBO，调用本项目求解，再用 PyQUBO 解码。
3. [03_dimod_workflow.ipynb](03_dimod_workflow.ipynb)：D-Wave dimod BQM 的直接
   适配与显式 QUBO 转换，输出最佳解/全部轨迹的 SampleSet，并与精确枚举比较。
4. [04_jijmodeling_assignment.ipynb](04_jijmodeling_assignment.ipynb)：JijModeling
   2.x 建模指派问题，通过 OMMX 加罚项并导出 QUBO，恢复变量并验证原始约束。
   不适用于 JijModeling 1.x / `jijmodeling-transpiler` 的旧接口。

## 转换时需要注意

- 本项目最小化 `x.T @ Q @ x`，其中 `x` 为 0/1。QUBO 字典应先转换为
  NumPy 矩阵或 SciPy CSR；`Problem.from_qubo` 不接受字典。
- 字典中每个二次项只存一次即可，不必复制到矩阵两侧。若使用对称矩阵，
  非对角系数必须各分一半，否则二次项会翻倍。
- 显式保存 `labels` 与矩阵下标的对应关系，不假设前端变量按字母排序或
  OMMX ID 从零连续编号。稀疏重排序后的结果仍按原始标签顺序返回。
- `solution.energy` 是内部 Ising 能量；`solution.energy_original` 是传入
  `Problem` 的目标。`from_qubo(Q)` 没有外部常数参数，因此还要加上前端
  导出的 `offset`。`from_dimod(bqm)` 则已经包含 BQM 的 offset，不要重复加。
- 罚函数能量不等于原始目标，除非该解满足约束。本项目是启发式求解器；
  `converged` 或 `max_steps` 都不是全局最优/可行性的证明。示例另外检查约束，
  并用小规模精确基准报告 gap，而不是把精确解替换成求解器返回值。
- `batch_size` 是同一个问题的独立轨迹数。`return_all=True` 时，
  `values` 形状是 `(batch_size, n_vars)`；标量能量属于最佳轨迹，
  `batch_energies` 为各轨迹的内部 Ising 能量。

## 重跑验证

在上述环境、仓库根目录运行（执行副本写入临时目录，不覆盖原 Notebook）：

```bash
mkdir -p /tmp/sbsolver-executed-notebooks
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  python -m jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=sbsolver-examples \
  --ExecutePreprocessor.timeout=300 \
  --output-dir=/tmp/sbsolver-executed-notebooks example/*.ipynb
```

每个 Notebook 都包含可执行断言，检查能量、标签映射或约束。
保存到仓库的 Notebook 不包含执行输出，避免机器路径和输出差异干扰版本管理。

已在独立的 Python 3.12 环境中完整执行四份 Notebook，使用 PyQUBO 1.5.0、
dimod 0.12.23、JijModeling 2.12.1、OMMX 2.9.5。平衡 Max-Cut 的割权重为 6，
单选项目成本为 1，指派成本为 5，均与各自精确基准一致；
这只是这些小实例的验证结果，不是一般最优性保证。
