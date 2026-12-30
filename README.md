# PlasmaAI · 一维静电泊松方程求解

**[迁移验证实验台](https://hanxoia.github.io/plasma-pinn-solver/transfer/)** · [算法推导与面试追问](docs/transfer_notes.md) · [评分约定](docs/transfer_protocol.md) · [逐项结果](docs/transfer/)

为原 PINN 项目补充变介质数值基线。63 × 63 平滑介质下，谱预条件把迭代中位数从 254 降至 13，加入学习初值后仍为 13。

**[算法实验室](https://hanxoia.github.io/plasma-pinn-solver/study/)** · [推导与面试实验](docs/defense.md) · [结果表](docs/study/)

从 32 个带 1% 噪声的电势读数反演高频电荷，神经反演的电势误差中位数约 0.069，电荷误差却达 0.658。可切换传感器数、频谱、噪声与二维重建图，并复核变系数 L 形区域的网格收敛。

Compare finite differences and PyTorch PINNs on two electrostatic boundary-value problems with analytic solutions. Inspect potential, electric field, residuals and sensitivity to initialization.

**[打开交互演示](https://hanxoia.github.io/plasma-pinn-solver/)**　·　[实验协议与推导](docs/protocol.md)　·　[逐次结果](docs/results/metrics.csv)　·　[复现与推理](#复现与推理)

**同一套权重从双精度换到单精度，还能保持原有排名吗？** 冻结网络隐藏层，用 63 个内点的电荷密度重新求解输出层。多尺度算例中，在相对截断阈值 1e−8 下，随机特征的电场误差中位数从 1.447e−4 升至 9.515e−3，已训练特征重求后仍约为 6.236e−4。用[交互演示](https://hanxoia.github.io/plasma-pinn-solver/#readout)切换算例、种子、物理量和截断阈值，检查结论能否复现。

![多尺度问题中，双精度和单精度电场误差及输出层系数范数随截断阈值的变化](docs/results/readout.png)

## 冻结特征与数值精度

保持接地因子 $x(1-x)$，比较原硬约束网络、重求已训练特征的输出层、只求随机特征的输出层。后两者用相同的 63 × 33 最小二乘系统设计，拟合时只读取源项。解析解只用于评分。以下各列为多尺度算例在种子 7、19、42 上的中位数，截断阈值固定为 1e−8。

| 方法 | 电势相对 L2，双精度 | 电场相对 L2，双精度 | 电场相对 L2，单精度 | 系数 L2 范数 | 960 个非训练点残差 RMS，双精度 |
|---|---:|---:|---:|---:|---:|
| 原硬约束 | 2.796e−4 | 1.015e−3 | 1.015e−3 | 2.026 | 0.4606 |
| 已训练特征重求 | 7.032e−5 | 6.236e−4 | 6.236e−4 | 1.017e3 | 0.2977 |
| 随机特征重求 | 1.471e−5 | 1.447e−4 | 9.515e−3 | 1.472e6 | 0.0271 |

**为什么要报告系数范数？** 随机特征在更小截断阈值 1e−12 下，双精度电场误差降到 9.331e−8，单精度却升至 2.900e−2。大系数相消可能放大舍入误差。这里所有最小二乘解均用双精度计算，切换精度只发生在求解之后。此实验未比较端到端运行时间，也没有验证任意新源项。

[66 行原始结果](docs/results/readout.csv) · [输出层求解](src/readout.py) · [常量电荷手算与数值测试](tests/test_readout.py) · [推导与评分规则](docs/protocol.md)

![单频与多尺度泊松方程的电势及绝对误差](docs/results/comparison.png)

*上排比较电势，下排展示逐点绝对误差。固定展示种子 7。图中误差下限仅用于对数显示，评分使用原值。*

## 接地边界能否保证内部准确？

在两端接地的一维区间内，给定无量纲电荷密度，求电势与电场。两个算例均有解析解，可独立验证模型。单频取 $a=0$，多尺度取 $a=0.08$。

$$
-\phi''=\rho,\qquad \phi(0)=\phi(1)=0,\qquad
\phi(x)=\sin(\pi x)+a\sin(6\pi x),\qquad E=-\phi'.
$$

基础对照中的三个求解器使用相同的 63 个内点及两个端点条件。训练过程只读取源项与边界，解析解留给评估。

| 求解器 | 如何求解 | 如何处理边界 |
|---|---|---|
| 有限差分 | 二阶中心差分，直接解三对角系统 | 在两端设零 |
| 软约束 PINN | 自动微分计算二阶导数，最小化方程残差与端点损失 | 边界均方损失权重为 100 |
| 硬约束 PINN | 同一网络和优化器，将输出乘以 $x(1-x)$ | 端点恒为零 |

## 结果

在 1,025 个等距坐标上比较相对 L2 误差。有限差分以 64 等分的节点解为基础，分别将节点电势和节点电场线性插值到评价坐标。PINN 在任意位置直接输出电势，电场通过自动微分求得。表中 PINN 的各列分别取种子 7、19、42 的中位数。

| 算例 | 方法 | 电势相对 L2 | 电场相对 L2 | 求解或训练时间（ms） |
|---|---|---:|---:|---:|
| 单频 | 有限差分 | 9.156e−5 | 4.132e−4 | 0.0475 |
| 单频 | 软约束 PINN | 2.765e−6 | 2.495e−5 | 2,612 |
| 单频 | 硬约束 PINN | **1.387e−6** | **6.720e−6** | 3,091 |
| 多尺度 | 有限差分 | 2.807e−4 | 6.419e−3 | 0.0540 |
| 多尺度 | 软约束 PINN | **9.906e−5** | **2.181e−4** | 2,326 |
| 多尺度 | 硬约束 PINN | 2.796e−4 | 1.015e−3 | 2,702 |

**精确满足边界仍可能产生内部误差。** 在演示页选择「多尺度」和种子 19。硬约束网络在两个端点的电势都为零，但全域电势相对误差达到 2.421e−3。换成种子 42，误差降至 7.737e−5。只检查端点或只选一次初始化，会漏掉这一差异。

**差分法更适合这里的快速求解。** 本机 CPU 上，64 等分的差分系统求解约需 0.05 ms，神经网络单次训练约需 2.3–3.2 s。两种方法使用相同内部位置，但计算量不同。进一步将差分网格加密至 256 等分，多尺度节点电势相对误差已降到 3.815e−5，最后一次加密的收敛阶为 2.001。网格扫描按节点比较，与上表的插值结果分开报告。

![训练损失曲线和有限差分网格收敛性](docs/results/convergence.png)

*虚线分别标记 Adam 阶段的结束与二阶收敛参考斜率。L-BFGS 可能在一次迭代内多次调用目标函数。*

## 复现与推理

使用 Python 3.12。在仓库根目录执行。Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活环境，Linux 或 macOS 可用 `source .venv/bin/activate`。

```bash
git clone https://github.com/hanxoia/plasma-pinn-solver.git
cd plasma-pinn-solver
python -m venv .venv
```

激活后安装依赖。以下命令使用 CPU 版 PyTorch。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

### 直接查询电势和电场

无需重新训练。输出 CSV 三列依次是无量纲坐标、电势和电场。

```bash
python -m src.predict --case multi --method hard --seed 7 --x 0 0.25 0.5 0.75 1
python -m src.predict --case sine --method fd --x 0.1 0.3 0.7
```

`--case` 可选 `sine`、`multi`，`--method` 可选 `soft`、`hard`、`fd`、`refit` 和 `random`。PINN 从 [JSON 权重](docs/results/weights) 加载参数，支持种子 7、19、42。有限差分每次直接求解，忽略种子。仅接受区间 [0, 1] 内的位置。

### 只重求输出层

```bash
python -m src.predict --case multi --method refit --seed 19 --rcond 1e-8 --x 0 .25 .5 .75 1
python -m src.predict --case multi --method random --seed 19 --precision float32 --x 0 .25 .5 .75 1
python -m src.run --readout-only --out docs/results --tables-only
```

`refit` 读取硬约束权重，`random` 只用种子初始化网络。第三条命令从已有权重生成 66 行 `readout.csv`，会更新指定目录内的同名表。只想试跑时，先将整个 `docs/results` 复制至 `build/audit`，再把 `--out` 指向副本。去掉 `--tables-only` 可同时在输出目录重绘图表与离线网页。

### 重新训练

```bash
python -m src.run --quick --out build/quick
python -m src.run --out build/full
python -m src.predict --folder build/full --case multi --method soft --seed 19 --x 0.33 0.66
```

快速命令只做流程核验。完整命令训练 2 个算例 × 2 种边界方案 × 3 个种子，共 12 个网络，另做 5 档差分网格扫描。每次运行会更新指定目录内的同名产物。打开 `build/full/index.html` 可离线查看自己的结果。已有数值表时可用 `python -m src.run --report-only --out build/full` 单独重绘。

正式配置固定 CPU 单线程、双精度，三个隐藏层各 32 个 tanh 单元。先用 Adam 训练 600 步，再用 L-BFGS 优化至多 220 次迭代。不同系统和库版本会影响浮点运算、优化轨迹和耗时。测试从保存的参数重新生成场值，并独立检查差分收敛、边界、自动微分和已发布指标。

[实验配置](docs/results/config.json) · [密网格解](docs/results/curves.csv) · [损失轨迹](docs/results/training.csv) · [网格扫描](docs/results/convergence.csv) · [代码](src) · [测试](tests)

## 适用范围与参考

这是解析构造的静电场数值基准，未使用真实等离子体量测。每个网络仅拟合一个给定源项，不能直接替代时间演化模拟中的通用泊松求解器。对新源项的迁移能力与端到端模拟性能需另行评估。

- Raissi、Perdikaris 与 Karniadakis 的 [Physics Informed Deep Learning, Part I](https://arxiv.org/abs/1711.10561) 介绍如何在神经网络训练中使用微分方程约束。
- [PlasmaNet](https://github.com/lionelchg/PlasmaNet) 展示神经网络在等离子体椭圆方程求解中的研究背景。
- 本项目的方程、消融实验、图表和演示均为独立设计，使用 AI 辅助实现与核验。未使用参考仓库的代码、数据或权重。
