# CH₄ 平面外场 GCMC

本目录覆盖用于独立验证的 12 个 TraPPE-UA CH₄ 外场状态，井势、高斯势和组合势各 4 个。体系为 285.846 K 的单组分周期盒，边长 37.2 Å，Lennard–Jones 截断为 12 Å，势在截断处平移，无尾修正。原始外场设计有 100 个 CH₄ 状态，本包收录参与留出验证的 12 个。均相密度扫描在 [bulk](../bulk/)。

## 复算 12 个参考剖面

在包根目录运行，依赖 Python 和 NumPy。

```bash
python gcmc/fields/field_workflow.py verify
python gcmc/fields/field_workflow.py verify --output runs/ch4_field_reference
```

原始外场 GCMC 每态 2 亿次生产尝试、2,000 帧。每帧只有分子质心的轴向坐标。320 个分箱的密度为 $\rho_j=C_j/(M L^2\Delta z)$，其中 $C_j$ 是该箱累计计数，$M$ 是帧数，$L$ 是盒长，$\Delta z=L/320$。重算从累计计数得到原网格密度，按箱重叠长度保守映射到 75 格点（0.496 Å），再检查与原求解档案的密度、盒内平均粒子数和 16 点 Gauss–Legendre 外势箱平均一致。参考记录的 $\beta\mu^*$ 范围为 −3.51676 至 0.17871，平均分子数范围为 11.5335 至 649.5375。

- [states.json](states.json) 保存归档场参数、单态输入、抽样统计和源文件哈希。
- [reference.npz](reference.npz) 保存累计计数、原始密度及其块标准误、75 格点参考密度和无量纲外势箱平均。各数组第一维按 `state_id` 排列。
- 重算可生成每态 NPZ，其中 `z_A` 和 `beta_v` 为求解输入网格与箱平均，`reference` 和 `reference_original` 是 75 和 320 格点的分子数密度（Å⁻³）。归档来自实验 `gcmc-prl-classic8-20261014/field_segments`，两个评估档 `picard_162318` 与 `gcmc_evaluation_162366` 中的 GCMC 参考逐元素一致。

把另一条同格式轨迹变成 320 格点轴向密度。

```bash
python gcmc/fields/field_workflow.py histogram F_CH4_009 path/to/field_frames.f64 runs/ch4_density.json
```

文件每帧为小端 float64 的五项帧头（试探步编号、粒子数、盒长、跟踪外场能量、重算外场能量），随后是粒子数个已折回盒内的分子质心坐标。

## 在另一台机器发起新模拟

使用带本目录外场补丁的 RASPA2 可执行程序。源版本为 `6e90ad94fab8440178ee06844362e0bf0e41e30f`，需要小端机器和 C 编译工具。已有该版本的 RASPA2 源树及 `src/.libs/libraspa2.a` 时，可从构建外场程序的命令开始。[RASPA2 源版本](https://github.com/iRASPA/RASPA2/tree/6e90ad94fab8440178ee06844362e0bf0e41e30f)

```bash
git clone https://github.com/iRASPA/RASPA2.git raspa2-src
git -C raspa2-src checkout 6e90ad94fab8440178ee06844362e0bf0e41e30f
(cd raspa2-src && autoreconf -fi && \
  CC=gcc CFLAGS='-O2 -Wno-error=incompatible-pointer-types' ./configure --disable-shared && \
  make -C src -j4)
python gcmc/fields/build_engine.py raspa2-src runs/field_engine

python gcmc/fields/field_workflow.py run F_CH4_009 \
  runs/field_engine/field_simulate_segment_gcmc runs/ch4_field_smoke \
  --trials 1000 --warmup 200 --stride 200
```

`run` 使用 [simulation.input.example](simulation.input.example)、共享力场和对应状态的外场配置。可用 `--raspa-dir` 指定 RASPA 数据目录。省略三个步数参数即使用 1 亿次预热、2 亿次生产和 100,000 次生产尝试的采样间隔。引擎在 RASPA cycle 边界记录常规帧并强制记录终止帧，运行脚本核对准确终止步与前后外场能量。新结果写至指定的新目录，`profile.json` 为轴向直方图，`field_frames.f64` 为 COM 原始输出。短程命令用于检查安装和外势接入。历史参考使用 1,000 万次尝试的分段及重启衔接，因此同设置的独立整段新运行会产生新的 MC 样本。

已从干净的 RASPA2 源码构建引擎，并用井势、高斯势和组合势各完成一次短程运行。三次运行均记录 200 次预热、1,000 次生产和 5 帧，跟踪与重算外场能量的最大绝对差为 $4.55\times10^{-12}$ RASPA 内部能量单位。

## 外势与活度

令 $\bar z=z\bmod L$ 为折回盒内的分子质心坐标，井势采用

$$
\beta V_{\mathrm{well}}(z)=s\left[\max\left(0,
\frac{|\bar z-L/2|-wL/2}{(1-w)L/2}\right)\right]^p.
$$

$s$ 是无量纲井壁高度，$w$ 是平坦井宽相对盒长的比例，$p$ 是井壁指数。每个高斯项为 $h_i\exp[-(\bar z-\mu_i)^2/(2\sigma_i^2)]$，其中 $h_i$ 是无量纲振幅，$\mu_i$ 与 $\sigma_i$ 是以 Å 计的中心和宽度。高斯在折回坐标上直接取值，组合势为井势与全部高斯之和。外场配置首行写 `well <开关> <s> <w> <p>`，次行写 `gauss <数量>`，随后逐行写 `<h_i> <mu_i> <sigma_i>`。温度的倒数能量尺度为 $\beta=1/(k_B T)$。

RASPA 输入以 `FugacityCoefficient 1.0` 将 $P=k_B T\exp(\beta\mu^*)/\sigma_{\mathrm{ref}}^3$ 作为活度对应的压力输入，其中 $k_B$ 是玻尔兹曼常数，$\sigma_{\mathrm{ref}}=3.72$ Å。外场补丁在交换试探中包含分子质心外势的 Boltzmann 权重，平移与转动通过 RASPA 能量差路径计入外势。[外势参数化来源，第 3 节](https://pure.uva.nl/ws/files/262686588/sm.pdf)
