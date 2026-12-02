# 分子 GCMC 力场文件

[CO₂ 文件](CO2/)与 [H₂O 文件](H2O/)来自本项目的 RASPA2 均相 GCMC 生产段。每个目录有分子定义、位点质量与电荷、Lennard-Jones 参数及混合规则。参数文件按对应生产段原样保存。

| 分子 | 归档力场 | 位点电荷（e） | Lennard-Jones 位点参数（ε/kB，σ） |
|---|---|---|---|
| CO₂ | TraPPEForceField，刚性三位点 | C +0.6512，O −0.3256 | C (29.933 K, 2.745 Å)，O (85.671 K, 3.017 Å) |
| H₂O | TIP4P/2005，刚性四位点，归档目录名 UFF-TIP4P | O 0，H +0.5564，M −1.1128 | O (93.2 K, 3.1589 Å)，H 和 M 无 Lennard-Jones 项 |

各做纯组分 GCMC 时，把对应目录下的三个文件放在模拟工作目录。RASPA2 输入使用下面的设置，方括号里的物种替换为 CO2 或 H2O。

~~~text
Forcefield Local
CutOffVDW 10
ChargeMethod Ewald
EwaldPrecision 1e-6
CutOffChargeCharge 10
Component 0 MoleculeName [物种]
 MoleculeDefinition Local
~~~

原生产段采用 Lorentz–Berthelot 混合规则，Lennard-Jones 势在截断处平移，关闭尾修正。CO₂ 的 C–O 距离是 1.16 Å。H₂O 的 M 位点距 O 0.1546 Å，位于 H–O–H 角平分线上。两个目录的同名文件各自配套使用。现有 CH₄、C₂H₄ 的自动提交流程使用其原有力场设置。

归档核对位置分别为均相生产态 B00000 和 B00001 的第一段续跑，来源与项目原模型清单中的 SHA-256 一致。文件来源沿用 [RASPA2 许可](../bulk/LICENSE-RASPA2)。

PNAS 的 Bui 和 Cox 在经验势对照里也使用 TIP4P/2005 水与 TraPPE CO₂。这里提供的是本项目归档中的 RASPA2 实际运行文件。[PNAS 论文](https://doi.org/10.1073/pnas.2610049123)
