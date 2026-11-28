# 统一拓扑与自动质检

## 力场组合

| 母力场 | 溶剂和离子 | 1–4 静电 / 普通 LJ 缩放 |
| --- | --- | --- |
| AMBER ff19SB | `amber19-all.xml` 与 `amber19/opc.xml`，采用 OPC 四点水及配套离子 | (1/1.2) / (0.5) |
| CHARMM36m | `charmm36_2024.xml` 与 `charmm36_2024/water.xml`，采用带氢位点 LJ 的 CHARMM 改型 TIP3P 及配套离子和 NBFIX | (1.0) / (1.0)，保持原生表中的专用 1–4 参数 |

OPC 由 OpenMM 的四点 TIP4P-Ew 坐标盒提供初始摆放。装配之后按 OPC 的 O–H 与 H–H 约束对齐坐标，再计算 (M) 虚拟点。CHARMM 水同时保留氧、氢位点的 LJ 及其离子配对作用。母力场的 XML 文件、实际装配的离子和溶剂模型记录在 IR 与 QC 报告中。 [ff19SB 原始论文](https://doi.org/10.1021/acs.jctc.9b00591) · [CHARMM36m 原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5199616/) · [OpenMM 内置力场](https://docs.openmm.org/latest/userguide/application/02_running_sims.html#force-fields)

## 装配和导出

- `assemble_topology` 接受 PDB、mmCIF、选定模型和原子映射。Gemmi 读取作者链和残基编号及已有连接。OpenMM 补齐标准残基的氢，加载母力场及通过 `template_files` 传入的补充力场 XML。
- 输入可包含跨链共价连接。配位对作为几何检查记录。需要键合金属模型时，设置 `bond_coordination=True` 并提供覆盖相关配位键、角和非键项的参数模板。
- 一个拟合补丁携带零基簇索引。在完整系统中保留封端以外的明确映射，使用母力场原有的键拓扑和非键例外项。跨度、平衡角与对应力常数按明确单位处理，谐波能量形式为 (E=kDelta^2/2)。CHARMM CGenFF 的 12–6、NBFIX 和 1–4 规则核对原生系统的实际配对表。
- 通过 `solvent_padding_nm`、`ionic_strength_molar`、`positive_ion`、`negative_ion` 和 `neutralize` 配置显式溶剂和离子。离子放置使用已映射拟合电荷和实际 LJ 半径。

`topology-ir.json` 中的原子和拓扑项使用零基索引。源原子索引保留结构文件中的一基模型原子顺序。IR 包含原子类型、残基模板、跨链键、CMAP、Urey–Bradley、谐波面外项、1–4 例外、NBFIX、溶剂盒、约束和虚拟点，以及拟合和模板的溯源记录。长度单位为 Å，能量单位为 kcal/mol，电荷单位为电子电荷。 [ParmEd 拓扑模型](https://parmed.github.io/ParmEd/html/structure.html)

| 目标引擎 | 输出 |
| --- | --- |
| AMBER | `system.prmtop`、`system.inpcrd`、`system.frcmod`、`system.mol2`。CHARMM36m 使用 CHAMBER prmtop。prmtop 定义完整体系势能，frcmod 提供可移植的加和参数记录 |
| GROMACS | `system.top`、`system.gro`、`system.itp`。TOP 与 ITP 使用相对引用，保留普通和特殊配对项、CMAP、周期面外项及 CHARMM Type-5 角 |
| OpenMM | `system.xml`、`system.pdb` 和 `system.cif`。CIF 适合保留多字符链名和较大体系的坐标身份 |

对新化学组分、水模型以外的虚拟点或特别的 1–4 规则，以已赋参的输入模板和目标引擎能表达的物理形式为准。装配阶段会对无法确定的原子映射和不具备等价表示的项报错。不同引擎的求解精度、初始输出坐标精度和运行控制参数由相应引擎设置。

## 自动质检

`run_quality_control` 在 OpenMM 中应用刚性约束、最小化，并执行可配置步数的短 NVT 平衡。报告按阈值检查体系净电荷和势能变化，以及键长、键角偏差和金属配位的距离、角度漂移。报告保留拟合诊断和预先声明的参数来源。QC 通过后可使用 `with_positions` 把平衡后的坐标用于三个引擎的输出。

`assemble_capped_cluster_topology` 对明确封端的同一套 QM 原子赋参。`evaluate_mm_surface` 可仅去掉待拟合的 proper 二面角项，以每个 QM 构象的 MM 能量作为拟合基线。对完整体系的 QC，可在独立的封端体系上比较同一组构象的 QM 与 MM 相对能量，用 Pearson 相关系数和 RMSE 验收。对自定义封端，使用覆盖完整原子图的模板或同一几何和拓扑约定下预计算的 MM 能量。

```python
from pathlib import Path

from openmm import app

from uniprotff.quality import run_quality_control
from uniprotff.topology import assemble_topology, export_topology, with_positions

system = assemble_topology(
    Path("structure.pdb"),
    forcefield="ff19sb",
    solvent_padding_nm=1.0,
    ionic_strength_molar=0.15,
)
qc_dir = Path("runs/simulation/qc")
report = run_quality_control(system, qc_dir, steps=100)
if report["passed"]:
    accepted = app.PDBxFile(str(qc_dir / report["artifacts"]["equilibrated"])).positions
    export_topology(with_positions(system, accepted), Path("runs/simulation/exports"))
```

## 硫酸化糖胺聚糖

使用 `build` 直接装配基于沉积坐标的 `SGN`、`IDS` 和兼容糖链。在 ff19SB 路径中，LEaP 使用 GLYCAM06j-1 的原生糖苷连接模板、`SO3` 和 `ROH`。装配针对已占据的氧位点选择模板，从库中读出被替换基团的电荷，并在实际的 N 或 O 连接原子上施加 GLYCAM 电荷修正。质检按糖醛酸及硫酸基数目独立核实糖链整数电荷。OPC 水和盐按构建选项添加，糖基原子保持可追溯到原始编号。

质检报告的 `geometry_reference` 记录漂移采用的坐标基准。原生糖链装配用沉积结构中有映射的原子计算输入至平衡的几何漂移。全体系的键长和键角仍与各自力场的平衡值比较。 [GLYCAM 糖胺聚糖参数](https://pmc.ncbi.nlm.nih.gov/articles/PMC5464424/) · [GLYCAM 衍生基团电荷规则](https://glycam.org/docs/help/2014/04/04/adding-chemical-derivatives-to-glycam-residues/index.html)

