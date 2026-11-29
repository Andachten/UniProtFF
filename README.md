# UniProtFF

UniProtFF 将实验 PDB 或 mmCIF 转成可追溯的分子模拟输入。它能识别特殊化学组分，修补可建模的结构缺失，复用母力场或用 ORCA 拟合所需参数，再完成溶剂化、拓扑导出和质量验证。日常使用从 `show`、`build` 和 `simulate` 开始。需要开发新参数时，也可以逐步调用切簇、量化和拟合命令。

![UniProtFF 白底矢量总览图。上排展示实验结构修补、化学识别和 ORCA 参数化，下排展示母力场装配、多引擎输出与模拟验收。](docs/assets/UniProtFF-graphical-abstract.svg)

[矢量原图](docs/assets/UniProtFF-graphical-abstract.svg) · [安装与迁移](docs/install.md) · [技术提案](docs/proposal.md) · [功能与验证记录](docs/proposal-validation.md)

## 安装与快速使用

在自己管理的 Python 3.12 或更新环境中安装。普通结构查看和标准 OpenMM 构建使用 Python 依赖。需要 ORCA、原生 Amber 工具或 GROMACS 时，`config` 会引导配置对应路径，`doctor` 会核对工具和本地资产。

```bash
python -m pip install uniprotff
uniprotff config
uniprotff doctor --verify
```

也可在源码根目录执行 `python -m pip install .`。需要使用清华镜像时，可在单次 `pip` 命令中加 `-i https://pypi.tuna.tsinghua.edu.cn/simple/`。`config show` 显示生效配置及来源。切换工作区、离线安装和迁移检查点的步骤见安装指南。 [安装与迁移](docs/install.md)

```bash
uniprotff show structure.cif
uniprotff build structure.cif --ff ff19sb -o runs/my-system
uniprotff simulate runs/my-system --ns 10
uniprotff trajectory-qc runs/my-system
```

从源码检出后，可用 `examples/ala-tripeptide.pdb` 运行前两条命令。`build` 默认采用 **ff19SB 和四位点 OPC**、1.35 nm 溶剂边距及 0.15 mol/L 盐浓度。`--ff charmm36m` 切换为 **CHARMM36m 和 CHARMM 改进 TIP3P**。`simulate` 默认使用 CPU，配置了支持 CUDA 的 GROMACS 时可以用 `--gpu 0` 选择设备。 [命令参数与示例](#命令参考)

## 实验结构与化学状态

| 功能 | 处理内容 |
| --- | --- |
| 结构检查 | `show` 汇总组分、金属位点、沉积链接和一基源原子编号。`inspect` 查看坐标清单，`analyze` 输出更完整的化学分类和连接证据。支持用 `--json` 读取结构化结果。 |
| 生物组装体与添加剂 | `build --assembly 1` 应用指定的沉积生物组装体。`--remove-additives` 过滤常见游离添加剂，`--remove-component` 和 `--keep-component` 按 CCD 编号控制。 |
| 缺失重原子与断点 | `build --repair` 补建标准残基及受支持修饰的缺失重原子，为确认的肽链断点建立母力场原生自由端。报告区分观察坐标、补建坐标、链编号映射和需要证据的位点。 |
| pH 与微观状态 | `--ph` 配合 PROPKA 的蛋白环境 pKa 预测，处理组氨酸互变异构、可滴定位点和可用的金属供体证据。受支持的独立有机配体会在 CCD 化学图上枚举质子化与互变异构候选，并记录结构约束和竞争态。 |
| 实验记录与化学证据 | 解析作者链名、插入码、模型、替代构象和沉积连接。已声明的拓扑键、候选共价连接及配位接触分别保留证据与原子映射。 |

生成模型可用于更长的**蛋白链内部连续缺段**。默认使用冻结的 ESM-2 8M 序列编码和 flow matching，在两侧实验主链锚点之间采样 N、Cα、C 和 O，并用附近同链和邻链条件筛选。PDBFixer 重建标准侧链，OpenMM 松弛新坐标。程序只插入通过闭合、手性和碰撞检查的新重原子，逐字段核对已有实验原子。随包检查点覆盖 **1–12 个标准氨基酸**，对复合物可选 ESM-C 300M。未解决的内部区间、末端缺失及整条未观察链各有报告。 [补链模型、复合物与遮挡评估](docs/gap-repair.md) · [结构准备](docs/structure_preparation.md)

```bash
python -m pip install 'uniprotff[gap]'
uniprotff models esm2 --download
uniprotff repair-gaps structure.cif -o repaired.cif
uniprotff build repaired.cif --repair --ff ff19sb -o runs/repaired
```

## 特殊组分与连接

| 类型 | 当前可用路径 |
| --- | --- |
| 非天然氨基酸与肽 | 自动识别库中已有的 ncAA、D 型氨基酸及受支持的修饰侧链。`ncaa` 显示两套母力场的具体模板、可修复原子与生产验收。含非标准连接的环肽或修饰肽需要相应的残基模板或位点补丁。 [ncAA 模板](docs/ncaa.md) |
| 共价与跨链连接 | 读取二硫键、异肽键、共价配体和血红素等沉积连接，保留跨残基原子映射。已经验证的连接可由目录或母力场模板装配，新的跨链化学可通过切簇和拟合生成位点补丁。 [化学识别和切簇](docs/chemistry.md) · [c 型血红素](docs/c_type_heme.md) |
| GFP 发色团 | 识别和展示发色团，保留与原蛋白骨架的连接。`uniprotff show GFP.cif --view GFP.png` 输出 PNG，多位点可用 `--site A:66` 选择。可视化依赖通过 `uniprotff[view]` 安装。 [发色团装配](docs/chromophore.md) |
| 糖基化和硫酸化糖 | 按糖间键与糖蛋白挂接装配 N/O 糖基化，支持库中的硫酸化糖胺聚糖。报告记录异头构型、挂接位点、N/O 硫酸化、净电荷以及实际加载的糖模板。 [糖链与硫酸化验收](docs/validation.md) |
| DNA、RNA 与辅因子 | 对母力场支持的核酸进行拓扑装配。修饰碱基、加合物和配体使用匹配的模板或映射参数。目录收录已有证据的核酸配位/共价案例，以及 FAD、FMN、NAD 和 NADH 等辅因子。 [特殊核酸案例](docs/advanced_nucleic_cases.md) · [参数目录](docs/parameter-catalog.md) |
| 金属与有机金属 | 分别处理非键离子、显式成键配位及 ff19SB/OPC 的 Li–Merz 12–6–4 模型。电子态报告收集氧化态、自旋和配位证据。对重元素可选择有配套基组的标量相对论 ECP 或全电子 X2C、DKH、ZORA。 [金属、元素覆盖和相对论](docs/parameter-catalog.md) |

可用 `--metal-model auto|nonbonded|bonded|12-6-4` 选择模型。用 `--metal-site 123=bonded` 覆写指定金属位点，序号来自 `show` 的一基原子编号。需要新参数的显式键合位点使用已映射的键、角与电荷。12–6–4 路线使用保留 C4 项的 Amber 和 OpenMM 导出，生产可由 `simulate --engine openmm` 执行。 [拓扑与质量控制](docs/topology-qc.md)

## 参数复用、ORCA 与拟合

```bash
uniprotff params ethanol --ff ff19sb --verify
uniprotff ncaa HYP --verify
uniprotff elements Pt
uniprotff build structure.cif --ff ff19sb --auto-param -o runs/parameterized
```

`--auto-param` 优先使用母力场和本地 `parameters/catalog.json`。对未收录、具备 CCD 化学图且符合适用范围的独立有机配体，ff19SB 路径可生成 ORCA RESP 电荷与 AmberTools GAFF2 模板。CHARMM36m 配体可复用适配的 CHARMM/CGenFF 模板，`cgenff` 可从已有 RTF、PRM、STR 提取参数。特定的已登记参数可用 `--preset ID`，自定义模板用 `--template`，位点补丁用 `--cluster` 与 `--params`。条目保存力场、化学态、适用范围、来源、SHA-256 和可用的验收证据。`elements` 分别统计沉积坐标、参数模型和已核验的生产记录。 [参数目录](docs/parameter-catalog.md)

| 阶段 | 工作与证据 |
| --- | --- |
| 切簇和原子映射 | 按作者链和残基号选中心，提取改造侧链、共价界面或金属第一配位壳。补氢、封端、记录电子态和拟合目标，并保存源原子到 QM 索引的对应关系。 |
| 构象与量化 | 使用 RDKit 生成候选，用 ORCA 的 GFN2-xTB 和受支持的 ANI-2x 筛选。`qm` 执行优化、Hessian/频率、ESP 和松弛二面角扫描，可生成主链 φ/ψ 的二维 CMAP 网格。电子态证据不足时，在报告中指出待核对的位点。 |
| 作业恢复 | 按簇和哈希复用已验证的结果。自动处理 SCF 恢复及必要的虚频重新优化，记录尝试、收敛和软件版本。支持本地与 Slurm 执行。 |
| 参数拟合与可信度 | 改进 Seminario 法提取键与角，RESP 处理 ff19SB 电荷，受约束的周期拟合修正二面角与 CMAP。使用匹配构象的 QM/MM 数据，记录误差、可辨识性、留出构象与适用范围。 |

ff19SB 的 ESP 路径默认使用气相 HF/6-31G*，RESP 约束整数净电荷、封端分组和适用的骨架锚点。CHARMM36m 默认继承母力场电荷，电荷重拟合使用标定过的 ESP 或水相互作用目标。量化流程依据电子态与元素选择起始方法，保留每次实际运行的基组和相对论设置。原始结构原子序号从 1 开始，QM 与补丁索引从 0 开始。 [ORCA 工作流](docs/qm-workflow.md) · [拟合方法、CMAP 和数据格式](docs/fitting.md)

```bash
uniprotff cluster examples/ala-tripeptide.pdb --chain A --residue 2 -o runs/ala-cluster.json
uniprotff qm runs/ala-cluster.json --output-dir runs/ala-qm
uniprotff pipeline examples/ff19sb-smoke.toml --output-dir runs/ff19sb-smoke
```

`pipeline` 用 TOML 串联结构、QM、共同构象参照、拟合和交付，可从同一输出目录恢复。随源码的两个 `*-smoke.toml` 使用低成本量化方案验证执行链。 [工作流示例](examples)

## 母力场、导出与动力学

| 母力场 | 配套水和离子 | 保留的势能定义 |
| --- | --- | --- |
| ff19SB | 四位点 OPC 和配套离子。糖链路线使用 GLYCAM06j-1。 | 原生 CMAP、虚拟点及 1–4 参数。标准 Amber 1–4 Coulomb 缩放为 1/1.2，LJ 缩放为 1/2。 |
| CHARMM36m | 带氢 LJ 的 CHARMM 改进 TIP3P 和配套离子、糖和糖肽补丁。 | 原生 1–4、NBFIX、CMAP、Urey–Bradley 和 improper。 |

拓扑 IR 保存原子的来源索引、原子类型、连接、约束、虚拟点及非键例外。在 `build` 或 `assemble` 中用可重复的 `--format` 选择导出。

| 引擎 | 主要输出 | 用途 |
| --- | --- | --- |
| GROMACS 2026.4 | `system.top`、`system.itp`、`system.gro` | 构建、单点能和 `simulate` 的生产路径。 |
| Amber 26 | `system.prmtop`、`system.inpcrd` | 原生 Amber 或适用的 CHAMBER 拓扑及能量对照。辅助配体 `.mol2`、`.frcmod` 随适用参数工作流生成。 |
| OpenMM | `system.xml`、PDB/mmCIF 坐标 | 构建质量控制、跨引擎对照及受支持的生产路径。 |

`simulate` 从通过质检的构建目录启动，自动选择可用导出。默认流程包含能量最小化、100 ps NVT、200 ps NPT 和 10 ns 生产。重复相同命令可校验并续跑已有检查点。Amber 输入可交给外部 Amber 运行，CLI 的内置生产引擎为 GROMACS 与 OpenMM。 [拓扑与引擎适用范围](docs/topology-qc.md) · [阶段和验收记录](docs/validation.md)

## 怎样核对一个结果

```bash
uniprotff build structure.cif --ff ff19sb --repair --energy-parity -o runs/validated
uniprotff energy-parity runs/validated --periodic
uniprotff simulate runs/validated
uniprotff trajectory-qc runs/validated
```

1. **构建 QC** 在 OpenMM 中最小化并短程平衡，核对净电荷、键长、键角、已映射配位几何和可用的 QM/MM 曲面。`qc/qc-report.json` 记录各项结果。通过后才发布 `exports/` 中的引擎文件。
2. **跨引擎一致性** 用 `--energy-parity` 检查三种格式在同一帧的能量分项。`energy-parity --periodic` 在兼容的溶剂化导出上检查周期 PME 能量和力，报告参与比较的分项、约束、网格误差、阈值及未覆盖项。12–6–4 等具有特定引擎适用范围的 Hamiltonian 单独记录。
3. **轨迹验收** 核对最终检查点、轨迹实际时间、文件哈希、水盒、热力统计及原子映射几何。可对独立重复运行估计采样精度，记录可用观测量的相关时间、有效样本量及复现实验。

在报告中分别查看**拓扑通过、动力学稳定性、生产时长和采样精度**。参数目录里的生产时长仅对相应化学态、力场、水模型和可核验轨迹有效。 [QC 与生产证据](docs/proposal-validation.md) · [拓扑和质检字段](docs/topology-qc.md)

## 命令参考

| 命令 | 主要用途 |
| --- | --- |
| `config`、`doctor`、`models` | 配置可选外部程序，校验环境、参数和固定版本的编码器。 |
| `show`、`inspect`、`analyze` | 结构预览与发色团可视化，坐标及化学清单。 |
| `repair-gaps` | 使用沉积序列和固定实验锚点补建缺段。 |
| `params`、`ncaa`、`elements` | 查询可复用参数、非天然残基模板与元素覆盖。 |
| `cluster`、`prepare`、`run`、`qm` | 切簇，生成与执行 ORCA 作业，组织系列 QM 计算。 |
| `cgenff`、`fit` | 读入 CHARMM/CGenFF 参数源，拟合可映射的力场补丁。 |
| `build`、`assemble`、`qc` | 装配、溶剂化、导出和 OpenMM QC。 |
| `simulate`、`energy-parity`、`trajectory-qc` | 生产和续跑、跨引擎一致性、轨迹及采样验收。 |
| `pipeline` | 从 TOML 配置运行可恢复的端到端流程。 |

```bash
uniprotff --help
uniprotff build --help
python -m unittest discover -s tests -v
```
