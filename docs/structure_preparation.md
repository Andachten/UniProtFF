# 结构修复、质子化与原生模板

## 缺失原子与肽链断点

`prepare_structure` 选取指定模型，以 mmCIF 输出所有保留的原始构象。报告中的 `observed_atom_mapping` 保存原始作者链、残基号、altloc、原子序号、坐标及输出原子索引。Gemmi 处理 PDB 和 mmCIF，PDBFixer 在选定的标准残基原子槽中补重原子。MSE、DAL、ALY 和 HYP 的局部重原子用 CCD 化学图与立体化学补建。新增位置需要至少三个非共线锚点。不完整的已知共价或配位端点进入诊断，整段未观测序列和未知组分保持已有观测范围。 [Gemmi](https://gemmi.readthedocs.io/en/stable/mol.html) · [PDBFixer 手册](https://github.com/openmm/pdbfixer/blob/master/Manual.html)

使用 `build --repair --cluster` 时，可传入针对原输入模型建立的簇。构建根据 `observed_atom_mapping` 转换观察原子的编号、链和模型，保持簇内 QM 顺序。若同时加载拟合补丁，构建先验证原绑定并在拓扑来源中保存转换前后的绑定，导出的原子来源仍指向观察模型。若相关观察原子被移除或复制，或组装体坐标变换涉及需要生成原子的簇，请以准备后的 mmCIF 作为建簇输入。

邻接肽段按沉积键和有相容 altloc 的骨架距离区分。缺少 C 或 N 时用 Cα 间距和可用的序列坐标作辅助。断段保留原作者链映射，末端用目标母库的标准自由端。新生成 OXT 通过观测 CA、C、O 定义平面，设 C–OXT 为 1.25 Å、CA–C–OXT 为 117°，并放在原 O 的对侧。已有 OXT 则保留。该过程处理蛋白肽链断点，核酸缺段和非标准末端需要相应化学模板。

F25 的 `runs/structure-preparation/dirty-split/` 保存 PDB 断点和双 altloc 验证。两段均补齐 OXT，Amber 与 CHARMM 各产生 66 粒子并通过 25 步 OpenMM。真实 1EMA 的 `1ema-prepared.json` 保留 1866 个原始原子以及 PHE64.C–CRO66.N1、CRO66.C3–VAL68.N 两条连接，补齐 44 个原子。ILE229 的 O–C–OXT 为 121.66°。 [RCSB 1EMA](https://www.rcsb.org/structure/1EMA)

## pH 依赖质子化

`plan_protonation` 的 `model` 方法使用常见参考 pKa。`propka` 方法在所选完整构象上运行项目内 PROPKA，然后映射回作者编号。普通蛋白的自动模式在包括 pH 7 的条件下使用可用的环境 pKa。遇到 PROPKA 投影容量限制时使用参考值并记录原因。计划逐位点记录 pKa、候选、已选状态、显式观测氢、侧链电荷和 OpenMM 状态。PROPKA 返回的耦合关系和金属配位约束一并输出。报告中的质子化比例区间计算 pKa 上下扰动 1 个单位后的敏感性，在有明确约束或耦合时仅供参考。`add_planned_hydrogens` 调用 OpenMM 生成 H，再核对观测原子和供体上的 H 数。已明确的二硫键、观测质子、指定残基状态和用户覆盖纳入判断。PROPKA 3.5.1 对 Python 3.14 的兼容处理仅作用于单个配置对象。PROPKA 有限于静态结构估计，接近 pKa 的状态标为不确定。现有模块将 N/C 端 pKa 写入报告，极端 pH 需要的非常规末端及 TYR/ARG 去质子状态需对应母库模板。 [PROPKA 算法](https://doi.org/10.1021/ct100578z) · [OpenMM Modeller](https://docs.openmm.org/latest/api-python/generated/openmm.app.modeller.Modeller.html)

在 1.50 Å 的 1AKI pH 5 实测中，PROPKA 给出 GLU35 pKa 6.367、ASP52 pKa 4.731，选择 GLH 和 ASP。参数来自 Amber 或 CHARMM 各自的原生库，实际 OpenMM 粒子和羧基氢电荷记录于 `runs/structure-preparation/1aki/applied-ph5.json`。 [RCSB 1AKI](https://www.rcsb.org/structure/1AKI)

### 与配体共享的微态记录

有 CCD 或显式 SMILES 的适用有机配体使用 Dimorphite-DL 生成溶液质子化候选，由 RDKit 枚举互变异构体。候选保持原重原子身份与连接，保留沉积的氢和已有原子电荷，使用有效的显式金属供体约束，并检查近邻可滴定残基的极性接触。通过审查的候选按溶液范围、结构证据和互变异构评分选择。接近的候选及取舍理由写入报告。接触评分给出当前结构上的相容性，不提供结合自由能或联合布居。

同一微态记录进入簇、拟合溯源与整体系装配报告。传入已建立的簇时，构建默认继承簇的 pH。原生糖、发色团、部分修饰和经过验证的金属位点保留其库的固定微态策略，构建报告注明边界。已明确的配体 SMILES 保持其指定化学态。 [Dimorphite-DL](https://doi.org/10.1186/s13321-019-0336-9) · [RDKit 互变异构](https://www.rdkit.org/docs/source/rdkit.Chem.MolStandardize.rdMolStandardize.html)

## 金属供体

已注释且几何合理的过渡金属–Cys 接触可选 CYM。His 供体所在环氮保留无氢状态，金属双齿羧酸接触可支持羧酸去质子化。低置信度距离候选以诊断形式保留。Cys 的氢生成在 OpenMM 中使用 CYX 的无 S–H 规则，实际硫醇盐与二硫键通过化学图和原生模板区分。配位选择保持原拓扑的键合或非键合方式，显式的质子状态冲突会触发诊断或报错。

真实 1CA2 三个 Zn 供体选择 HIS94→HID、HIS96→HID、HIS119→HIE，输出中三个配位氮均无氢。`runs/structure-preparation/1ca2/applied-ph5.json` 记录供体距离和原配位模式。合成 Zn–Cys 回归验证 CYM 有效，非键合项未变为共价键。 [RCSB 1CA2](https://www.rcsb.org/structure/1CA2)

## 生物组装体与结晶添加剂

可按沉积组装 ID 应用 Gemmi 的作者或软件指定变换。报告保留源链、变换矩阵、原子来源及连接。默认保留异质组分。选用 `remove-crystallization` 时才考虑去除常见离散结晶添加剂。自动过滤保护沉积的共价和配位边、普通水，以及邻近离子、配体或多处聚合物位点的候选。用户还可按 CCD ID 保留或明确选择去除。组装范围排除与添加剂变更都有原始原子索引。

9GXH 组装 1 的产物保存在 `runs/structure-preparation/biological-assembly.cif`。过滤自动移除一个 EDO（4 原子），保留 1466 个源原子和配位钾，结果中两条作者链分别映射为 A1 和 C2。 [RCSB 9GXH](https://www.rcsb.org/structure/9GXH)

## 原生 CHARMM36m 的 DAL 与 ALY

内部 D-丙氨酸 `DAL` 映射到官方 DALA，Nε-乙酰赖氨酸 `ALY` 保持官方同名模板。通过 PSFGen 与 ParmEd 读取 MacKerell 发布的 RTF、PRM 和 stream，数值校对每个特殊残基的原子类型和电荷。DALA 使用 CTD1 和官方 24×24 CMAP，逐点满足 (E_D(φ,ψ)=E_L(-φ,-ψ))。ALY 保留 CT1、原生主链 CMAP 和侧链酰胺。残基名、alpha 碳几何手性和全部沉积原子映射均验证。该入口覆盖内部 DAL/ALY 与常规肽邻居，非标准末端、其他配体或特殊共价连接需要相应含参拓扑。 [官方 D-氨基酸 stream](https://www.charmm-gui.org/?doc=open_toppar&filename=stream%2Fprot%2Ftoppar_all36_prot_c36m_d_aminoacids.str) · [CHARMM 非标准氨基酸](https://doi.org/10.1021/acs.jctc.1c00254)

合成 ALA–DAL–ALY–ALA 用例位于 `runs/structure-preparation/native-dal-aly/`。原生 CHARMM36m 与改良 TIP3P 一共 3644 粒子，初始盒长 3.39630 nm。OpenMM 100 步、GROMACS `grompp -maxwarn 0` 和 25 步短程验收均已实际通过。显式导出的 1–4 项与全模型通过 OpenMM、GROMACS、Amber 同帧能量对照，CMAP 数值的引擎间差异为 (6.68 × 10⁻⁵) kJ/mol。参数来源、位点分配与验收报告分别在 `charmm36m/preparation-report.json` 和 `charmm36m/energy-parity/energy-parity.json`。

GROMACS 完成 10.0 ns，检查点达到 5,000,000 步，保留 1001 帧。按每帧周期盒作最小镜像校正后，两个 α 碳在全部轨迹帧保留指定手性。ALY 的 Nζ–乙酰 C 键长为 1.247–1.414 Å。通用轨迹验收和位点审计分别在 `charmm36m/md/trajectory-qc.json` 和 `charmm36m/trajectory-sites/summary.json`。
