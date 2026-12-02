# GCMC 最小复现包

本目录提供 **CH₄、C₂H₄ 的均相 GCMC**、**CH₄ 的 12 条外场 GCMC**、均相质心后处理和原版 CH₄ 低波数 ξ-SOG 训练。直接使用附带的 CH₄ 数值标签即可复算训练。

| 内容 | 入口 |
|---|---|
| 分子定义、质量、电荷与分子间位点对参数 | [CH₄](force_fields/CH4/molecule.def) · [C₂H₄](force_fields/C2H4/molecule.def) · [LJ 混合规则](force_fields/force_field_mixing_rules.def) |
| CO₂、H₂O 分子 GCMC 力场 | [RASPA2 参数与使用说明](force_fields/README.md) |
| 显式 C–H 对 | [OPLS-AA 原子对示例](force_fields/C-H-oplsaa.json)，分开列出分子间非键 LJ 参数和分子内 CT–HC 谐和键 |
| 均相模板和引擎构建 | [均相操作说明](bulk/README.md) · [simulation.input 模板](bulk/simulation.input.example) |
| 外场模板、引擎构建、剖面复算 | [外场操作说明](fields/README.md) · [simulation.input 模板](fields/simulation.input.example) |
| 低波密度 SOG 与 ξ-SOG | [训练及标签接口](ch4_sog_low_k/README.md) |
| CH₄ 外场 Picard 求解 | [密度与克赛版共用入口](ch4_picard/README.md) |

CH₄ 采用一个联合原子位点，C₂H₄ 采用两个 CH₂ 联合原子位点。对应的均相和外场 MC 都按原批次的位点对势运行。显式 C–H 文件是单独的全原子参数示例，两类力场采用各自的混合规则。目录内的刚性分子由分子定义固定构型。

## 换一台机器后提交

准备 Python 3.10 或更新版本、NumPy，以及按上表构建的 RASPA2 引擎。均相和外场各有自己的引擎构建入口。命令从仓库根目录运行。
Slurm 节点需要能访问仓库、Python 环境、引擎和输出目录。队列和账号在需要时通过 `--partition`、`--account` 指定。

均相一键提交整个 CH₄ 密度扫描。数组结束后，依赖任务自动汇总成 `runs/ch4_bulk/CH4.npz`。

```bash
python gcmc/workflow.py bulk --species CH4 \
  --engine /path/to/raspa2-bulk/bin/simulate --raspa-dir /path/to/raspa2-bulk \
  --output runs/ch4_bulk --concurrent 12
```

CH₄ 用 285.846 K 和 37.2 Å 的立方盒。无量纲化学势为 $\beta\mu^*=-4+4.5i/299$，$i=0,\ldots,299$。
它是等差的**化学势网格**，平衡数密度由 GCMC 的平均分子数产生。原始 300 个状态的分子数密度为
0.000377–0.013491 Å⁻³。生产默认每态 2 亿次试探，前置平衡 1 亿次试探，每 10 万次存一帧。
改用 `--species C2H4` 可提交乙烯的原始 300 点网格，默认温度和盒长随物种切换。

外场一键提交原来用于 CH₄ 独立验证的 12 例。每例在自己的已知外场和逸度下采样，并输出对应数密度剖面。

```bash
python gcmc/workflow.py fields \
  --engine /path/to/field-build/field_simulate_segment_gcmc --raspa-dir /path/to/raspa2 \
  --output runs/ch4_fields --concurrent 12
```

两条命令均可加 `--dry-run` 检查数组和参数，或在没有 Slurm 的机器上用 `--local` 顺序运行。
冒烟测试可选均相 `--start 0 --stop 1` 或外场 `--case F_CH4_009`，并加
`--warmup 200 --trials 1000 --stride 200`。短运行用来核对模板和输出格式，均相质量筛选会把五帧标为未达标。
结果中的 `plan.json` 保留提交条件。可从同一目录按数组索引调用 `python gcmc/workflow.py one <plan.json> <索引>` 检查或补跑未生成的工况。

## 后处理到 SOG

均相引擎每帧输出分子质心。后处理按同一波数壳统计非零波矢的 $S(k)$，用
$c_2(k)=[1-S(k)^{-1}]/\rho$ 得到过量二阶参考。零波矢单独用粒子数涨落。
逐态 `labels.json` 保留质量筛选与误差估计。汇总的标签 NPZ 按化学势编号排序。
从已有均相二进制轨迹可直接用 `python gcmc/bulk/postprocess.py --help` 查看单态后处理入口。

用随包的实际标签短测，或用刚汇总的完整合格 CH₄ 标签重训。

```bash
python gcmc/ch4_sog_low_k/train.py runs/ch4_sog_smoke --epochs 1
python gcmc/ch4_sog_low_k/train.py runs/ch4_sog --labels runs/ch4_bulk/CH4.npz --epochs 150
python gcmc/ch4_sog_low_k/train.py runs/ch4_density_sog --model density_sog --epochs 150
```

原版监督范围是 14 个低波壳、128 个独立方向。实际训练为均相 $c_1$ 与 $c_2$ 的归一化损失。
