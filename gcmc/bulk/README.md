# 均相 GCMC

本流程用 RASPA2 在固定温度、体积与逸度下采样 CH₄ 或 C₂H₄ 的单组分流体。体系是无外场的立方周期盒，初态为空盒。平移、随机平移、旋转和交换的输入权重依次为 0.4、0.1、0.3、0.2。

## 引擎

在小端 Linux 上安装 Python 3、Git、`patch`、GCC、make、Autoconf、Automake 和 Libtool。从交付仓库根目录运行下列命令。补丁沿用原批次的精确试探计数与质心记录，RASPA2 仍负责分子能量及移动接受判断。 [原 RASPA2 版本](https://github.com/iRASPA/RASPA2/commit/6e90ad94fab8440178ee06844362e0bf0e41e30f) · [许可证](LICENSE-RASPA2)

```bash
bulk_patch="$PWD/gcmc/bulk/raspa2-bulk-com.patch"
raspa_prefix="$PWD/raspa2-bulk"
git clone https://github.com/iRASPA/RASPA2.git raspa2-source && (
  set -e
  cd raspa2-source
  git checkout --detach 6e90ad94fab8440178ee06844362e0bf0e41e30f
  patch -p1 < "$bulk_patch"
  mkdir -p m4
  autoreconf -fi
  ./configure CFLAGS="-O2 -std=gnu11 -fcommon -Wno-error=incompatible-pointer-types" \
    --disable-shared --prefix="$raspa_prefix"
  make -j2
  make install
)
```

已有同一补丁版本的引擎时，可直接提供可执行文件和含 `share/raspa` 的安装前缀。

## 输入与输出

下面是 CH₄ 的短运行，用于验证安装和轨迹接口。提交实际计算时使用计划中的移动次数。[对应的 RASPA2 输入模板](simulation.input.example)

```bash
python3 gcmc/bulk/run_bulk.py --species CH4 --beta-mu-star -4 \
  --warmup-trials 100 --production-trials 200 --sample-every 50 \
  --engine ./raspa2-bulk/bin/simulate --raspa-dir ./raspa2-bulk \
  --output runs/bulk-ch4-smoke
```

模板由运行脚本生成。手动调用引擎时，在工况目录中将模板保存为 `simulation.input`，复制所选分子定义为 `CH4.def` 或 `C2H4.def`，再复制三个共用的力场文件。环境变量 `CDFT_BULK_WARMUP_TRIALS`、`CDFT_BULK_TARGET_TRIALS`、`CDFT_BULK_SAMPLE_EVERY` 分别指定预平衡试探次数、生产试探次数和采样间隔。模板中的两项循环数是安全上限，运行脚本分别设为预平衡和生产试探次数加一。移动尝试计数包含拒绝和无可移动分子时的试探。

| 流体 | 默认温度（K） | 默认盒边长（Å） | LJ 截断半径（Å） | 活度参考直径（Å） |
| --- | ---: | ---: | ---: | ---: |
| CH₄ | 285.846 | 37.2 | 12 | 3.72 |
| C₂H₄ | 423.51 | 39.6 | 10 | 3.96 |

用 `--temperature-k` 和 `--box-a` 更改温度 $T$ 与盒边长。指定 `--fugacity-pa` 时直接输入逸度 $f$。指定 `--beta-mu-star` 时，按原批次的定义计算 $f=k_\mathrm{B}T\,10^{30}\exp(\beta\mu^*)/\sigma_\mathrm{ref}^3$，其中 $k_\mathrm{B}=1.380649\times10^{-23}$ J/K，$\beta\mu^*$ 为无量纲活度坐标，$\sigma_\mathrm{ref}$ 使用表中的 Å 数值。由于 `FugacityCoefficient` 固定为 1，RASPA2 的 `ExternalPressure` 数值等于 $f$（Pa）。

原批次按 `-4 + 4.5*k/299`（`k=0…299`）扫描活度坐标。首段预平衡 100,000,000 次，生产每 100,000 次保存一帧。生效的批次目标是每个状态生产 200,000,000 次，通过 10,000,000 次的分段与端点重启完成。此处运行脚本从空盒执行一个完整工况，生产与预平衡长度由命令给出。

工况目录包含 `simulation.input`、复制的力场文件、输入和引擎哈希 `case.json`、RASPA2 日志与重启文件。`bulk_complete.json` 记录帧数、最后一次试探的索引及文件哈希。二进制 `com-frames.f64` 的每帧含 8 个小端 float64 头字段，依次为生产试探索引、分子数 $N$、$L_x,L_y,L_z$（Å）、$T$（K）、两个 0，随后是 $N\times3$ 个按分子排列的质心坐标（Å）。引擎按位点质量计算质心并把它映射到周期盒内。每到设定间隔记录一帧，终点未与间隔对齐时额外保存终点帧。

## 分子定义与位点对势

[`CH4/molecule.def`](../force_fields/CH4/molecule.def) 定义一个 CH₄ 位点，质量 16.04246 u。[`C2H4/molecule.def`](../force_fields/C2H4/molecule.def) 定义刚性分子，两个 CH₂ 位点各 14.02658 u，间距 1.33 Å，分子质心位于中点。两份分子定义逐字节复制自 `gcmc-prl-classic8-20261014/models`。位点质量、电荷和非键参数取自该批次冻结的 RASPA2 `TraPPEForceField` 输入，所有列出的位点电荷为 0。 [RASPA2 的参数说明](https://github.com/iRASPA/RASPA2/tree/6e90ad94fab8440178ee06844362e0bf0e41e30f#force-fields-used-as-examples-in-raspa)

[`pseudo_atoms.def`](../force_fields/pseudo_atoms.def) 给出质量和电荷，[`force_field_mixing_rules.def`](../force_fields/force_field_mixing_rules.def) 给出分子间位点对的 LJ 参数。[`force_field.def`](../force_fields/force_field.def) 列出零条覆盖规则。LJ 势在截断处平移为零，无长程尾修正。对不同位点，Lorentz–Berthelot 规则对直径取算术均值，对阱深取几何均值。CH₄–CH₂ 混合项仅用于说明参数关系，纯组分工况各自只调用本组分的对势。显式 C–H 原子对需要自己的原子类型和相互作用参数。

| 位点对 | $\epsilon/k_\mathrm{B}$（K） | $\sigma$（Å） | 设定依据 |
| --- | ---: | ---: | --- |
| CH₄–CH₄ | 158.5 | 3.72 | 原 RASPA2 输入 |
| CH₂–CH₂ | 56.0 | 3.96 | 原 RASPA2 输入，用于本批次 C₂H₄ |
| CH₄–CH₂ | 94.21253 | 3.84 | 由上述两行按 Lorentz–Berthelot 计算 |

原 RASPA2 混合规则文件在 CH₄ 行注明 Martin、Thompson 与 Nenoff，在 CH₂ 行注明 Dubbeldam 等人的烷烃联合原子模型。C₂H₄ 分子定义的首行另注明 Wu 等人的乙烷与乙烯研究。表中参数直接取本批次实际输入。 [Martin 等，2001](https://doi.org/10.1063/1.1360256) · [Dubbeldam 等，2004](https://doi.org/10.1021/jp0376727) · [Wu 等，2015](https://doi.org/10.1016/j.ces.2014.07.019)
