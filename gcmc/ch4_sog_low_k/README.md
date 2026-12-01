# CH₄ GCMC 低波数密度 SOG 与克赛 SOG

这个共用入口支持原始 1,427 参数的密度 SOG 和 4,199 参数的克赛（Xi）SOG。训练使用 285.846 K、边长 37.2 Å 的立方盒中 300 个均相 CH₄ GCMC 状态。非零波矢的整数指标满足 $1\le |\mathbf n|^2\le16$，每对 $\pm\mathbf n$ 取一个方向，共 14 个壳、128 个独立方向，对应 $k=0.169$–$0.676\ \text{Å}^{-1}$。

## 运行

在仓库根目录执行。建议使用 Python 3.10 或 3.11 的虚拟环境。训练需 NumPy、SciPy 和 PyTorch，可按仓库根目录的版本范围安装。验证环境为 NumPy 1.26.2、SciPy 1.11.4 和 PyTorch 2.12.0。

```bash
python -m pip install 'numpy>=1.24,<2' 'scipy>=1.10,<1.16' 'torch>=2.4'
python gcmc/ch4_sog_low_k/train.py runs/ch4-density-sog --model density_sog --epochs 150
python gcmc/ch4_sog_low_k/train.py runs/ch4-xi-sog-smoke --epochs 1
python gcmc/ch4_sog_low_k/train.py runs/ch4-xi-sog --epochs 150
```

默认使用 CPU、单线程、批大小 24 和随目录附带的训练标签。可用 `--device cuda` 切换设备，或用 `--labels <NPZ>` 指定同格式的标签文件。输出目录须是新路径。训练开始和结束时程序都会比较非均相标量自由能的自动微分结果与均相解析导数。

输出 `weights.pt` 保存模型状态字典、所选的 `model` 和 `domain=CH4-GCMC`。输出 `summary.json` 记录两项归一化损失以及训练集、留出集上的 RMSE、R² 和相对 RMSE，其中 `c2_A3` 以 Å³ 计。

密度 SOG 在每个空间点使用一个约化分子数密度 `q`。局部网络和六个可学习宽度的高斯空间项共同输出标量过量自由能。在均匀状态下按实测波矢监督 $c_1$ 与 $c_2$。外势测试时同一自由能对当前密度求导，可用 [Picard 求解器](../ch4_picard/README.md) 直接加载训练输出。[密度模型定义](density_sog.py)

## 标签和计算约定

[`data/CH4.npz`](data/CH4.npz) 是原训练使用的完整标签档案，SHA-256 为 `346058cba287738b73424464f416a83e1caa1c6e33f691d98df58ffae799f755`。它可用 `numpy.load(path, allow_pickle=False)` 读取。

| 字段 | 形状 | 用途 |
| --- | --- | --- |
| `state_id`、`mu_index` | 300 | 状态标识与化学势编号。按 `mu_index` 排序，余数 `mu_index % 10 == 5` 的 30 个状态留出 |
| `box_A`、`density_A_minus3`、`beta_mu_star` | 300 | 盒边长 $L$、数密度 $\rho$、无量纲化学势 $\beta\mu^*$ |
| `mode_norm_squared` | 14 | 壳的整数模长平方 $\lvert\mathbf n\rvert^2$ |
| `independent_modes`、`c2_k_A3` | 300 × 14 | 每壳的独立方向数、每壳的 $c_2$ 标签（Å³） |

令 $\sigma=L/10$，约化密度为 $q=\rho\sigma^3$。一阶标签为 $c_1=\ln q-\beta\mu^*$。二阶标签按原壳映射复制到各独立方向，并在训练时换成 $c_2/\sigma^3$。两项 MSE 分别除以各自训练标签的均方，再相加。

[`fixed_kernel.py`](fixed_kernel.py) 将密度映射到 128 个固定克赛通道。核使用 8 个宽度在 0.5–2.5 Å 间按几何级数排列的径向高斯和 16 个实球谐分量（$0\le\ell\le3$），截断半径为 5 Å。原始盒以每轴 75 点的周期网格离散，核无拟合参数。[`xi_sog.py`](xi_sog.py) 定义标量过量自由能，包含局域项、六个高斯空间项和四组球谐残差项。训练通过该标量的负一阶和负二阶密度导数拟合 $c_1$ 和 $c_2$。

## 复核

在同一 CPU 环境中，独立程序与原始训练入口的标签、固定核、初始化权重及一轮训练权重逐元素一致，两者的一轮指标相同。载入原训练 150 轮权重时，两入口的留出预测也逐元素一致，此时留出 $c_1$ 的 R² 为 0.99786，$c_2$ 的 R² 为 0.99806、RMSE 为 7.57 Å³。

密度 SOG 的原始 150 轮模型在 30 个均相留出状态上的 $c_1$、$c_2$ R² 分别为 0.99827、0.99326，$c_2$ 的 RMSE 为 14.09 Å³。原权重的 12 条外场均收敛，剖面相对误差中位数为 3.71%。求解器兼容这个版本的权重格式。
