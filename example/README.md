# sbsolver 中文示例

第一次使用，从 [01 · 快速入门](01_quickstart.ipynb) 开始。已有模型可直接跳到对应示例。
六份 Notebook 都可以用新内核独立运行，只使用 CPU，不需要 GPU、云账号或外部数据集。
完整参数表见[项目 README](../README.md#options)。

## 按任务选择示例

| 你想做什么？ | 打开 | 运行后看什么？ |
|---|---|---|
| 从 NumPy 或 SciPy CSR 构造问题，切换算法，启用早停 | [01 · Ising 与 QUBO](01_quickstart.ipynb) | 两个相反自旋的能量为 −1；单选 B 的矩阵目标为 −4，加回常数后成本为 1 |
| 把 PyQUBO 字典转换成 CSR，再解码结果 | [02 · 平衡 Max-Cut](02_pyqubo_maxcut.ipynb) | 两组各有两个顶点，最优割权重为 6，对应最小能量 −6 |
| 导入 dimod BQM，导出最佳样本或全部轨迹 | [03 · dimod 工作流](03_dimod_workflow.ipynb) | 最优项目为 A，成本为 1；聚合后的出现次数之和应等于轨迹数 |
| 通过 JijModeling 和 OMMX 添加罚项、恢复变量并验证约束 | [04 · 三人三任务指派](04_jijmodeling_assignment.ipynb) | 每行每列之和均为 1；最优指派成本为 5 |
| 判断 dSB 的增量计算和边界冻结省去了哪些更新 | [05 · dSB 诊断](05_dsb_options.ipynb) | 基线计算 40 行；两项都开启时，检查翻转触及的非零项和跳过次数 |
| 给整数变量分配位宽，检查整数与自旋的转换 | [06 · 整数二次多项式](06_integer_polynomial.ipynb) | 两个变量展开为五个自旋；大包 2 个、小包 3 个时目标为 0 |

表中最优值是这些小问题的**核对基准**，不是每次运行的保证。SB 是启发式求解器；
示例用枚举或手算独立核对目标，不会用精确解替换求解结果。

## 安装与启动

在仓库根目录使用 **Python 3.11 或 3.12**。以下命令适用于 Bash，建议单独建环境，
避免 OMMX 等依赖与已有项目的 protobuf 版本冲突。

```bash
python -m venv .venv-examples
source .venv-examples/bin/activate
python -m pip install -e . -r example/requirements.txt
python -m ipykernel install --sys-prefix --name sbsolver-examples \
  --display-name "Python (sbsolver examples)"
python -m jupyterlab example/
```

**只运行 01、05、06** 时，可将上面的安装行换成
`python -m pip install -e . jupyterlab ipykernel`。其他示例按需加装：

| 示例 | 在已激活的环境中运行 |
|---|---|
| 02 | `python -m pip install "pyqubo>=1.5,<2"` |
| 03 | `python -m pip install -e ".[dimod]"` |
| 04 | `python -m pip install "jijmodeling>=2.12,<3" "ommx>=2.9,<3"` |

04 使用 JijModeling 2.x 的接口，不适用于 1.x 的 `jijmodeling-transpiler`。
全部示例的版本范围以 [requirements.txt](requirements.txt) 为准。

在 JupyterLab 或 VS Code 选择 **Python (sbsolver examples)**，然后重启内核并运行全部单元格。
首次求解可能需要 Numba 编译。若提示找不到 `sbsolver`，在 Notebook 中运行以下代码，
检查解释器是否来自刚才的虚拟环境；无需手动改 `sys.path`。

```python
import sys
print(sys.executable)
import sbsolver
print(sbsolver.__version__, sbsolver.__file__)
```

## 如何核对自己模型的结果

### 先确认目标函数

`Problem.from_qubo(Q)` 最小化 `x.T @ Q @ x`。例如交叉项 `10*x[0]*x[1]`，
可以只写 `Q[0, 1] = 10`（另一侧为零），也可以两侧各写 5。两侧都写 10 会让该项翻倍。
字典不能直接传入；按[示例 02](02_pyqubo_maxcut.ipynb) 保留标签并构造 CSR。

| 你拿到的量 | 含义 | 何时加常数？ |
|---|---|---|
| `result.energy` | 最佳轨迹的内部 Ising 能量 | 加上 `problem.offset` 才是传入模型的目标 |
| `result.energy_original` | 传给 `Problem` 的原始目标 | 用 `from_qubo(Q)` 时，另加前端导出的外部常数；用 `from_dimod(bqm)` 时，BQM 常数已包含在内 |
| `result.batch_energies` | 每条轨迹的内部 Ising 能量，仅在 `return_all=True` 时返回 | 与 `energy` 使用同一套换算规则 |

遇到差异时，先用同一个赋值比较 `problem.energy(values)` 与手算公式。若差值始终相同，检查常数；
若差值随赋值变化，检查交叉项、符号和变量顺序。**带罚项的目标不一定是原始成本**：
先检查约束，再比较可行解的成本或割权重。

### 再确认拿到的是哪条轨迹

`batch_size` 是同一个问题的轨迹数，不是问题数。以下代码接在[项目 README 的 QUBO 示例](../README.md#sparse-qubo-with-multiple-starts)
之后，也适用于单条轨迹或只返回最佳解的配置：

```python
if result.values.ndim == 1:  # return_all=False
    best = result.values
else:  # return_all=True，形状为 (batch_size, problem.n_vars)
    index = 0 if result.best_index is None else result.best_index
    best = result.values[index]

print(dict(zip(problem.labels, best.tolist())))
print(problem.energy(best), result.energy_original)
```

即使内部做过稀疏重排序，列顺序仍对应 `problem.labels`。不要假定标签已排序、OMMX ID 连续，
或整数变量数等于自旋数。对整数问题，输出按 `n_vars` 排列，初始位置 `x0` 则按 `n_spins` 指定。

## 批量验证

安装完整依赖并注册内核后，在仓库根目录运行。每份 Notebook 都会从头执行；
输出副本放在临时目录，不覆盖仓库中的源文件。

```bash
out=$(mktemp -d)
echo "执行副本目录：$out"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  python -m jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=sbsolver-examples \
  --ExecutePreprocessor.timeout=300 \
  --output-dir="$out" example/*.ipynb
```

若出现 `No such kernel`，在当前环境运行 `python -m jupyter kernelspec list`，
确认列表中包含 `sbsolver-examples`。若断言失败，先看失败单元格是在验证模型转换、可行性还是能量。
只有模型转换正确、搜索质量不足时，才考虑增加 `batch_size`、`n_steps` 或更换 `seed`。
