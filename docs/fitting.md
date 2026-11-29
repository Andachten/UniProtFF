# 局部参数拟合

`uniprotff.fitting.fit_cluster` 用固定 atom map 把 ORCA 计算和母力场参考参数转换成可复查的参数补丁。它接受已解析的 JSON 对象或文件路径，并记录每组数据和参数的来源。簇原子顺序与 Hessian、ESP 簇坐标、二面角扫描的每一帧一致，参数索引从 0 开始。

拟合补丁的 `cluster_binding` 保存原子数和有序原子身份及化学图的 SHA-256。整体系和封端簇装配都在使用参数前核对该绑定。自动补入的独立模板组分保留拟合簇的索引，补丁作用范围限于已绑定的原子。请将 `fit` 产生的补丁与对应的原始 `cluster JSON` 一起保存。无绑定的历史补丁只有在已归档的参数和原子映射成对匹配时可直接复用，其他旧补丁需用原簇重新拟合。通过 Python 手工编写参数时，可在确认每项索引对应原子后，用 `uniprotff.cluster_identity.cluster_binding(cluster)` 写入绑定。

| 母力场 | 电荷模型 | 溶剂对应 | LJ 来源 |
| --- | --- | --- | --- |
| `amber19sb`（`ff19sb`） | 联合多构象 RESP，保持簇总电荷、各封端组净电荷为零和主链锚点电荷 | OPC | 同族已定型参考 |
| `charmm36m` | 水相互作用或有来源的标定 ESP，保留给定锚点 | CHARMM-modified TIP3P | CGenFF 或相容 CHARMM 参考的原子类型、LJ 和显式 1–4 LJ |

ff19SB 的蛋白主链使用氨基酸特异性二维 CMAP。原生父拓扑保留其已有项，只有补丁明确列出的交互才参与替换。CHARMM-modified TIP3P 在氧和氢上均含 LJ 项。水相互作用校准使用这组参数，并随数据记录选用的水模型。 [ff19SB 原文](https://pubmed.ncbi.nlm.nih.gov/31714766/) · [CHARMM36m 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5199616/)

## ORCA Hessian

`hessian_path` 指向 ORCA `.hess`。读取优化几何和非质量加权笛卡尔 Hessian，检查矩阵维数、对称性和元素顺序。投影时用与键或变角方向对应的 3×3 非对角块特征系，变角投影按共享同一臂的邻近变角平均贡献修正。近平角采用垂直曲率采样平均并记录说明。非正投影和低于 −20 cm⁻¹ 的虚频进入诊断。可通过簇的 `fit_targets.bonds` 和 `fit_targets.angles` 限定参与拟合的项。 [Allen、Payne 与 Cole，改进 Seminario 法](https://doi.org/10.1021/acs.jctc.7b00785)

## 二面角与 CMAP

每份 `scan_paths` 文档包含 `atoms`、`angles_degrees`、`qm_energies_hartree`、`mm_energies_kcal_mol`。MM 基线需要使用每个 QM 帧的同一坐标，并排除将被替换的二面角项。可提供 `geometries_angstrom` 以使用实际帧角，这时输入角与帧角的周期差异加入诊断。可选 `periodicities` 默认取 `[1,2,3]`，`weight` 与 `point_weights` 影响拟合权重。每个构象单独消除能量偏置，再联合拟合周期系数。报告保存拟合前后相对能量、RMSE、条件数与 Pearson 相关系数。

每份 `cmap_paths` 文档提供两个四元 `torsions`、完整 `phi_degrees` 和 `psi_degrees` 轴、对应二维 QM 和 MM 能量。MM 基线排除该 CMAP 项，保留其余已经确定的背景能量。每个轴需为包含 0° 的同尺寸均匀周期网格。±180° 等周期重复点在检查接缝后合并，校正网格扣除任意整体能量偏置。结果的 `grid_kcal_mol[phi][psi]` 按从 0° 开始的角度组织。 提供逐帧坐标时，程序按 φ 外层、ψ 内层的顺序重算二面角。每帧必须在 0.5° 的周期差内复现标签，并通过键长和手性检查。程序重算的 MM 基线以校验值绑定母力场、水模型、网格坐标和基线能量。仅提供能量表的导入会在诊断里标注几何证据缺失。

### 独立 CMAP 验证

`qm` 在训练网格的半步偏移处预登记两条周期切线，分别用同一 ORCA 电子结构层级进行约束优化。独立点保存在 `qm-result.json` 的 `cmap_holdouts`，训练仍只读原始网格。`pipeline` 冻结候选参数，在相同坐标逐点计算原生和候选势能，并记录相对能 RMSE、最低采样点误判代价、两条切线的离散势能跨度误差及逐次删一点后的 RMSE 差范围。切线跨度反映采样点上的势垒，删一点后的范围表示对单点的敏感性。只有在完整独立网格上稳定改善相对能、同时保留或改善低点与切线跨度时，才应用候选 CMAP。候选参数与选择依据存放在 `fit/cmap-candidate.json` 和 `fit/cmap-validation.json`。

已有坐标 CMAP 可以把原始独立报告作为 `holdout` 对象放在同一个输入文件，原始 ORCA 记录与坐标相对该文件保存。程序重新核对原训练数据和各点证据。如果没有同层级的独立观测，pipeline 保留母势，普通 `fit` 仍可输出候选补丁。

有条件匹配的实验和轨迹时，可在拟合参考 JSON 的 `validation_observables` 记录逐项对照。每个 `observable` 提供 `measurement`、`native`、`candidate` 三组结果。每组含 `value`、`standard_error`、`unit`、`conditions` 和 `source`。记录的条件包括研究所需的构建、末端化学态、温度等，三组应一致。NMR 标量耦合可用 `uniprotff.observables.karplus_coupling_hz` 及原实验相应的 Karplus 系数逐帧计算，再从轨迹报告均值和经采样相关性调整的标准误。若原生值在约 95% 合并标准误范围内而候选落在范围外，程序保留原生 CMAP。此实验对照依赖条件相符的轨迹，独立 ORCA 点用于势能对照。 [丙氨酸肽 NMR 原始研究](https://pubmed.ncbi.nlm.nih.gov/17263399/)

## 电荷、边界和 LJ

`esp_paths` 每份文档含 `positions_angstrom`、`grid_bohr`、`potential_au`，以及有序 `elements`、整数 `charge` 与 `multiplicity`。也可附 `source`、`weight` 与 `point_weights`。`uniprotff qm` 自动绑定簇的有序原子与化学图，并记录量化构象校验值。缺少簇绑定的外部构象须逐原子匹配输入簇坐标。含原始作业、原子映射、源簇与产物校验值的旧归档，可传入归档内的原始 `esp.json` 恢复绑定。证据不全时，使用原簇与 `uniprotff qm` 重新生成 ESP。同一电荷向量同时对应所有构象，对每点使用以核间距计算的原子单位库仑核。RESP 解用硬等式约束，默认双曲线强度 0.0005、软化电荷 0.1 e，氢不受双曲线惩罚。可通过 `resp_restraint` 的 `strength`、`tightness_e` 和 `include_hydrogen` 调整。 [Bayly 等，RESP](https://doi.org/10.1021/j100142a004)

`reference` 可声明 `source`、`forcefield`、`water_model`。用 `anchor_charges_e` 把簇索引映射到母力场锚点电荷。簇 `fit_targets.backbone_anchors` 里的每个索引也可从 `nonbonded` 条目的 `charge_e` 获得约束值。程序用各原子的 `cap_group` 或封端子图识别封端，也接受显式 `cap_groups`。额外的 `equivalence_groups` 和 `charge_groups` 可约束等价位置和多片段总电荷。

`nonbonded` 条目含 `atom`、`type`、`sigma_angstrom`、`epsilon_kcal_mol`，支持 `charge_e`、`source` 和成对的 `sigma_14_angstrom`、`epsilon_14_kcal_mol`。可以传入母拓扑提取的索引字典或上述对象的数组。CGenFF 的类型和 LJ 直接来自有类型的参考体系，保持母力场的 1–4 与例外项。多个原子可以复用同一原子类型和 LJ 数据。

### CHARMM 水相互作用标定

带 `water_targets` 的参考需声明 `water_model: "charmm-tip3p"`。每个水目标给出溶质和水接触前的 `water_positions_angstrom`（按 O、H、H）以及 `qm_interaction_energy_kcal_mol`。可以提供 `positions_angstrom` 指定该构象的溶质坐标。给出 `contact_atoms: [solute_index, water_site_index]` 后，程序会按目标距离沿接触轴偏移刚性水几何。中性极性 HF/6-31G(d) 目标默认以 1.16 缩放能量，并在指定接触轴时将距离缩短 0.2 Å。带电目标默认能量系数 1、距离偏移 0 Å。可用 `energy_scale` 和 `distance_offset_angstrom` 设置实验校准值。 `stationary_weight` 可加入接触轴能量导数为零的目标。 [CGenFF 原始参数化协议](https://pmc.ncbi.nlm.nih.gov/articles/PMC2888302/)

程序在目标几何上按参考 CGenFF LJ 和 CHARMM 水 LJ 计算作用的非库仑基线。需要 NBFIX 等特定配对时，可提供同一目标几何下的 `non_coulomb_kcal_mol`，以及存在导数项时的 `non_coulomb_derivative_kcal_mol_angstrom`。只做 ESP 标定时，参考文档需声明 `esp_scale` 与 `calibration_source`，并保留未缩放的簇总电荷约束。

## 原生 CHARMM/CGenFF 参考文件

`uniprotff.references` 使用 ParmEd 读取用户提供的 `.rtf`、`.prm` 和 `.str`。读取顺序为拓扑文件、参数文件、stream 文件，同类文件沿传参顺序应用。仅含增量参数的配体 stream 需要同版本的 CGenFF 基础数据。每个索引显式绑定到残基模板名和模板原子名。

```python
from uniprotff.references import read_cgenff_reference, write_cgenff_openmm_xml

files = ["top_all36_cgenff.rtf", "par_all36_cgenff.prm", "ligand.str"]
reference = read_cgenff_reference(
    files,
    atom_templates={0: ["LIG", "C1"], 1: ["LIG", "O1"]},
)
# reference 可作为 fit_cluster(..., forcefield="charmm36m", reference=reference) 的参考文档

report = write_cgenff_openmm_xml(
    files,
    "ligand.xml",
    residue_names=["LIG"],
    parent_classes=["OT", "HT"],
)
```

索引参考保存模板原子名、类型、参考电荷、常规 LJ、原子类型 1–4 LJ 和涉及选定类型的 NBFIX。若原生文件区分常规和 1–4 的 NBFIX，两个数值均留在参数补丁中。CHARMM 水标定使用相应的溶质和 OT/HT 配对修正。来源记录包含原生文件的 SHA-256。 [ParmEd CHARMM 参数接口](https://parmed.github.io/ParmEd/html/api/parmed/parmed.charmm.html)

ffxml 转换使用 ParmEd 和 lxml，并复核选定模板的名称、电荷、类型、常规和 1–4 LJ。来自母力场的 NBFIX 伙伴类需在 `parent_classes` 中声明，加载时应由实际母力场定义。一个 OpenMM `NBFixPair` 在常规和 1–4 相互作用中使用同一对数值。两种原生 NBFIX 数值存在差别时，转换会提示使用原生索引参考，原有输出文件保留。 [OpenMM ffxml 的 LJ 定义](https://docs.openmm.org/latest/userguide/application/06_creating_ffs.html)

## 参数约定

- 长度用 Å，电荷用 e，平衡角和二面角相位用度。
- 键和角用 `E = 0.5 k Δ²`。键曲率是 kcal/mol/Å²，角曲率是 kcal/mol/rad²。
- 周期二面角用 `E = k (1 + cos(nφ − δ))`。振幅和 CMAP 网格用 kcal/mol。
- 矛盾约束、欠秩数据和接缝超出容差都会返回具体错误。诊断报告保存投影问题、约束误差和参考数据来源。装配时依据各引擎的能量表达式转换曲率和参数单位。
