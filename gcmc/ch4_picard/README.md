# CH₄ GCMC 外场 Picard 求解器

[求解入口](picard.py)使用已有的密度 SOG 或克赛 SOG。给定化学势与外势，求平面密度剖面和粒子数。依赖 Python、NumPy、SciPy 和 PyTorch。权重和外场输入由调用方提供。

## 调用

在仓库根目录执行：

~~~bash
python gcmc/ch4_picard/picard.py xi_sog /path/to/xi_weights.pt /path/to/field_inputs.npz runs/ch4_xi_picard
PYTHONPATH=/path/to/your/python/modules python gcmc/ch4_picard/picard.py \
  density_sog /path/to/density_weights.pt /path/to/field_inputs.npz runs/ch4_density_picard \
  --factory your_module:build_density
~~~

**build_density(state)** 从调用方已有代码构造 PyTorch 模型。求解器随后加载权重。历史密度版的适配如下，**fit_adjusted** 来自调用方自己的模型目录。

~~~python
from fit_adjusted import adjusted_model

def build_density(state):
    return adjusted_model(float(state["density_center"]), float(state["density_scale"]), "deep")()
~~~

密度模型的 **energy(q, k)** 接收轴向约化密度向量 **q** 和对应的非负 rFFT 波数 **k**，返回空间平均的无量纲过量自由能。
克赛版默认复用仓库现有的 [低波克赛接口](../ch4_sog_low_k/README.md)，使用固定核将当前密度转成克赛场。替换已有克赛构造器时也可传 **--factory**。两版按原 CH₄ GCMC 格式读权重，支持带 **model、domain、state** 的训练输出和直接保存的状态字典。默认最多 600 步，可通过 **--steps** 调整。

## 克赛的求和定义

位置 $\mathbf x$ 处的第 $(n,\ell,m)$ 个分量由所有截断范围内的位点贡献相加。

$$
\xi_{n\ell m}(\mathbf x)=\sum_i Z_i,K_{n\ell m}(\mathbf R_i-\mathbf x),\qquad
K_{n\ell m}(\mathbf r)=
\begin{cases}
e^{-r^2/(2s_n^2)} f(u) u^\ell Y_{\ell m}(\widehat{\mathbf r}), & r<r_c,\\
0, & r\ge r_c.
\end{cases}
$$

$i$ 是被累加的位点，$Z_i$ 是该位点的权重。原子模型取邻居的电子数，例如 C 取 6、H 取 1。
$\mathbf R_i-\mathbf x$ 按周期最小镜像计算，$r$ 是其模长，$r_c=5$ Å，$u=r/r_c$。
径向宽度 $s_n=0.5\cdot5^{n/7}$ Å，$n=0,\ldots,7$。
平滑包络 $f(u)=(1-u)^3(1+3u+6u^2+10u^3+15u^4+21u^5)$。
$Y_{\ell m}$ 是实球谐，$0\le\ell\le3$ 且 $-\ell\le m\le\ell$，共 $8\times16=128$ 个分量。
一个原子作中心时排除它自身，同一中心的邻居可以来自不同元素。
例如 C 和 H 位于同一距离 $r$ 时，两者对 $\ell=0$ 的合计贡献为 $(6+1)K_{n00}(r)$。
[参考求和函数](../ch4_sog_low_k/fixed_kernel.py)是 **weighted_site_sum(positions, site_weights, box, centers=...)**。
显式传空间中心时保留零位移核，省略 **centers** 时在每个位点上求和并排除自身。

### 这套 CH₄ GCMC 为什么没有显式乘电子数

原 GCMC 把每个 CH₄ 分子表示为一个质心位点。均相标签和求解输入都用分子数密度，
原权重训练时对每个质心用单位权重，即 $Z_i=1$。全原子定义中 C、H 分别有自己的位点和权重。
给每个 CH₄ 质心统一乘 10 会改变输入尺度，需要使用与该约定匹配的模型。

Picard 每一步持有当前的分子数密度场。原求解器等价于在三维周期格点上执行

$$
\xi_{n\ell m}(\mathbf x_j)=\Delta^3\sum_{\mathbf o}
 \rho_{\rm mol}(\mathbf x_j+\Delta\mathbf o)K_{n\ell m}(\Delta\mathbf o),
\qquad \rho_{\rm mol}=q/\sigma^3,\quad \Delta=L/N_z.
$$

$\mathbf x_j$ 是中心格点，$\mathbf o$ 是截断球内的整数格点偏移，$N_z$ 是轴向格点数。
外场只随 $z$ 变化，求解器先把核沿另两轴求和，再用轴向 FFT 实现同一离散卷积。
随后由 $\xi$ 计算过量自由能，沿 $q\mapsto\xi\mapsto F_{\rm ex}$ 求导得到 Picard 更新所需的 $c_1$。

## 输入与输出

输入使用 NumPy NPZ。多个外场可沿第一维堆叠，轴向格点数须相同。

| 输入键 | 形状 | 含义 |
|---|---|---|
| beta_v | [Nz] 或 [案例数, Nz] | 等距周期轴向格点箱平均的无量纲外势 |
| box_A | 标量或 [案例数] | 立方盒边长，Å |
| beta_mu_star | 标量或 [案例数] | 与模型训练约定一致的无量纲化学势 |
| bulk_reduced | 标量或 [案例数] | 独立均相数据估计的约化体相密度 \(\rho_b\sigma^3\)，历史 CH₄ 约定 \(\sigma=L/10\) |
| state_id | 可选，字符串标量或 [案例数] | 案例标识 |

每例输出一个 NPZ，含 **z_A、beta_v、initial_A3、ideal_A3、final_A3、history**。三个密度数组分别是体相储库 Boltzmann 初猜、同化学势的理想气体剖面、模型迭代末步，单位是 Å⁻³。
**history** 四列为迭代步、约化巨势、密度加权的 Euler–Lagrange 残差 RMS、1000 倍平均约化密度。
**summary.jsonl** 记录收敛状态、末步残差和积分粒子数。

Picard 映射为 \(q_{\rm map}=\exp(\beta\mu^*-\beta V_{\rm ext}+c_1)\)。
由模型的过量自由能求负一阶密度导数得到 \(c_1\)。更新采用阻尼和巨势线搜索，残差阈值为 \(2\times10^{-3}\)。
粒子数由求得的密度积分。求解输入只需外势和储库条件。
