# UniProtFF

UniProtFF 将 PDB/mmCIF 中的特殊化学组分映射到局部 QM 簇，用 ORCA 产生拟合数据，再根据母力场装配、质检并导出分子模拟体系。技术目标见 [提案](docs/proposal.md)。

## F25 运行

项目根目录为 `/home/b208/large_data/zb/design/UniProtFF`。Python 依赖在 `./.venv`，ORCA 6.1.1 和 GROMACS 2026.4 位于 `.local/`。项目内的 Amber 26 启动入口是 `.local/bin/pmemd26`。计算输出建议使用 `runs/`。

### 查看、装配、生产

```bash
cd /home/b208/large_data/zb/design/UniProtFF
./.venv/bin/uniprotff tests/data/chemistry_ala_tripeptide.pdb
./.venv/bin/uniprotff build tests/data/chemistry_ala_tripeptide.pdb --ff ff19sb -o runs/ala
./.venv/bin/uniprotff simulate runs/ala --gpu 0
```

`show` 也可显式调用。它报告特殊组分、共价连接和金属位点的输入原子序号。
用 `--json` 读完整原子映射，用 `-o PATH` 另存报告。
GFP 结构可用 `show GFP.cif --view GFP.png` 画出发色团，多位点时用 `--site A:66` 选择。
PNG 和交互 HTML 依赖可用 `./.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ -e '.[view]'` 安装到项目环境中。
F25 的 GFP 输入在 `runs/special-extra-10ns/chromophore/source/1EMA.cif`。 [RCSB 1EMA](https://www.rcsb.org/structure/1EMA)
F25 上的 `downloads/structures/1AAR.cif` 可用于核对双泛素的 Gly76–Lys48 异肽键。 [RCSB 1AAR](https://www.rcsb.org/structure/1AAR)

`build` 默认使用 ff19SB、母力场对应的水和离子、1.35 nm 溶剂边距和 0.15 mol/L 盐浓度。
它通过 OpenMM 质检后生成 GROMACS 文件，用 `--ff charmm36m` 换力场，用 `--format amber` 或 `--format openmm` 选择其他导出格式。
有自定义组分时通过 `--template` 提供相应模板，通过 `--cluster` 与 `--params` 加载映射补丁。

金属模型可用 `--metal-model auto|nonbonded|bonded|12-6-4` 选择。用 `--metal-site 123=bonded` 为单个位点覆写，其中 123 是 `show` 报告的一基原子序号。
坐标或结构注释里的配位接触作为几何证据保留。键合位点使用显式映射和有来源的键、角及电荷参数。

`simulate` 从质检通过的导出目录启动最小化、100 ps NVT、200 ps NPT 和 10 ns 生产。
`--gpu` 选择空闲 CUDA 设备，默认用 CPU。`--ns` 可调整生产长度。
再次执行同一条命令会从已有检查点继续。运行报告记录生产检查点的时间、轨迹实际保存时间及 SHA-256。

### 糖基化结构

对带沉积糖键的 PDB 或 mmCIF 使用同一条装配命令。

```bash
./.venv/bin/uniprotff build glycoprotein.cif --ff charmm36m -o runs/glycoprotein
./.venv/bin/uniprotff simulate runs/glycoprotein --gpu 0
```

程序从结构连接和分支表解析糖间键及 Asn、Ser、Thr 的挂接。ff19SB 使用 GLYCAM06j-1 和 OPC。CHARMM36m 使用发行版的糖、糖肽补丁及 CHARMM 改进 TIP3P。GROMACS 文件逐对保存原生 1–4 静电和 LJ 项。
装配时按指定水模型重建溶剂，并将移除的输入水数、实验原子映射、糖链接及立体化学警告写入报告。当前糖基化路线使用母力场的标准质子化状态，遇到缺失挂接原子或混合自定义补丁需要识别时会报明具体条件。
F25 的构建工具使用项目内 AmberTools 26、PSFGen 1.0.5 和 CHARMM toppar。需要使用其他安装位置时可设置 UNIPROTFF_AMBERTOOLS_HOME、UNIPROTFF_PSFGEN_PYTHON 或 UNIPROTFF_CHARMM_TOPPAR。

硫酸化糖胺聚糖使用同一条 `build` 命令。两套力场识别 `SGN` 和 `IDS` 的 N-、2-O-、6-O-硫酸化和沉积糖链连接。ff19SB 由 AmberTools 26 直接调用 GLYCAM06j-1 的 `SO3`、连接位点和还原端模板，从实际加载的库计算 N/O 连接原子的电荷修正，使用四位点 OPC。CHARMM36m 使用相应的原生硫酸化补丁和 CHARMM 改进 TIP3P。报告记录原子映射、硫酸化类型、净电荷和参数来源。 [GLYCAM 糖胺聚糖参数](https://pmc.ncbi.nlm.nih.gov/articles/PMC5464424/) · [CHARMM 硫酸化糖参数](https://pmc.ncbi.nlm.nih.gov/articles/PMC3367516/)

### 参数查询与元素覆盖

以 params ID --verify 查看本地参数文件、化学态和生产证据，以 build --preset ID 应用适用模板或映射参数。
以 elements Pt 查看沉积坐标、原生参数和已验收的生产体系。elements --verify 可重验缓存的实验坐标。
用 ncaa HYP --verify 查询非标准氨基酸的两套母力场模板、可修复原子和 10 ns 验证证据。 [ncAA 装配与验证](docs/ncaa.md)
[参数管理、元素清单与相对论选项](docs/parameter-catalog.md)

### 完整 ORCA 流水线

```bash
cd /home/b208/large_data/zb/design/UniProtFF
export UNIPROTFF_ORCA="$PWD/.local/orca-6.1.1/orca"
OPENMM_CPU_THREADS=1 ./.venv/bin/uniprotff pipeline examples/ff19sb-smoke.toml \
  --output-dir runs/ff19sb-smoke
OPENMM_CPU_THREADS=1 ./.venv/bin/uniprotff pipeline examples/charmm36m-smoke.toml \
  --output-dir runs/charmm36m-smoke
```

示例使用合成三肽及 HF/STO-3G 快速检查执行链。输入路径相对于 TOML 文件。生产项目依据拟合方案选择量化方法、目标残基和统计取样。

## 力场与溶剂

| 母力场 | 默认水及离子参数 | 势能定义 |
| --- | --- | --- |
| ff19SB | 四位点 OPC，加载 `amber19/opc.xml` 中的配套离子参数 | 原生蛋白 CMAP。标准库 1–4 Coulomb 约 0.833333，LJ 0.5 |
| CHARMM36m | CHARMM 改进的三位点 TIP3P，加载同一 CHARMM 发行版的水/离子库 | 氢带 LJ，保存 1–4 参数、NBFIX、CMAP、Urey–Bradley 和 CHARMM improper |

OPC 使用四位点水盒作初始摆放模板，装配后的原生约束、虚拟位点和离子由 OPC 参数决定。拟合报告和拓扑 IR 记录实际加载的文件与参数来源。 [ff19SB 论文](https://doi.org/10.1021/acs.jctc.9b00591) · [CHARMM36m 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5199616/)

## 分步操作

| 命令 | 输入与产物 |
| --- | --- |
| `show` | PDB/mmCIF → 易读的化学清单或 GFP 发色团图片 |
| `build` 和 `simulate` | 输入结构 → 质检后的拓扑、平衡和检查点验收后的生产轨迹 |
| `analyze` | PDB/mmCIF → 残基、修饰、配体、连接和金属配位的清单 |
| `cluster` | 按作者链与残基号选中心 → 局部坐标、封端、补氢、电子态、原子映射和拟合目标 |
| `prepare` 和 `run` | 单个 PDB/mmCIF 残基、XYZ 或簇 JSON → ORCA 作业和有记录的执行尝试 |
| `qm` | 簇 JSON → GFN2-xTB 筛选、优化/频率、ESP 和松弛二面角扫描 |
| `fit` | Hessian、多个 ESP 或同构象 QM/MM 能量数据 → 键合、电荷和非键参数补丁 |
| `cgenff` | 原生 RTF/PRM/STR → 索引参数参考和适用的 OpenMM XML 模板 |
| `assemble` 和 `qc` | 已知母力场或带拟合补丁的体系 → 原生溶剂化、最小化、短 NVT、报告和引擎文件 |
| `pipeline` | TOML 配置 → 可续跑的完整作业和验收目录 |

```bash
./.venv/bin/uniprotff analyze tests/data/chemistry_ala_tripeptide.pdb
./.venv/bin/uniprotff cluster tests/data/chemistry_ala_tripeptide.pdb \
  --chain A --residue 2 --output runs/ala-cluster.json
./.venv/bin/uniprotff qm runs/ala-cluster.json --output-dir runs/ala-qm
./.venv/bin/uniprotff --help
```

PDB/mmCIF 的源原子序号从 1 开始，QM 和补丁索引从 0 开始。默认读取项目 `downloads/ccd/` 中已有的 RCSB CCD 文件，可用 `--ccd` 提供更完整的组件库。用 `--charge`、`--multiplicity` 或化学覆写 JSON 核准金属、交联和质子化。非标准组分的系统装配需要相应母力场模板，配置中用 `template_files` 指定。模板决定原子类型、母力场非键规则和缺失项能否继承。

## 拟合与验收

- `[quantum]` 可设置 `generated_conformers`、`keep_conformers` 和 `scan_points`。也可用 `conformers` 列出按同一原子顺序准备的 XYZ。选中的 QM 扫描用同构象的母力场 MM 参照，拟合前去除相应的原二面角项。
- ff19SB 默认使用 HF/6-31G* ESP 和 RESP，锁定母力场骨架锚点并对各封端基团约束净电荷。CHARMM36m 默认保留母力场电荷，启用电荷重拟合时在 `reference` 中给出与改进 TIP3P 相容的标定 ESP 或水相互作用目标。
- `cmap_surfaces` 接受对应主链双二面角的周期二维 QM/MM 参考数据。输入字段、单位和质量诊断见 [拟合文档](docs/fitting.md)。
- `qm` 和 `pipeline` 自动选择起始量化方案。未指定基组时，普通簇用 def2-SVP，成键配位簇用 def2-TZVP，阴离子在同系列内使用弥散版本。按元素分派相对论处理。已存的方案由作业记录固定。电子态证据不足时，`qm-electronic-state.json` 记录具体位点和缺项。
- `opt-freq` 校验优化、SCF、原子映射、Hessian 对应坐标和振动频率。遇到弱虚频先收紧优化，遇到明显虚频自动沿最负的振动模向两侧扰动后再优化和计算频率。恢复尝试和选择保存在 `minimum-recovery.json`。量化工作流从通过验收的构象中选能量最低者。
- 在同一目录重新运行 `qm`、`run` 或 `pipeline` 可从已有结果和检查点恢复。已收敛的优化可直接恢复频率阶段。新结果的文件校验值写入报告，变更会触发所需的重新计算或导出。Slurm 模式用 `--executor slurm`，重新运行同一命令可附着到已有提交。
- 通过 OpenMM 质检后才写引擎导出目录，使用已验收的平衡坐标。生产模拟启动前校验构建验收报告及 GROMACS 输入。保留 `qc/qc-report.json`、`exports/topology-ir.json` 以及 AMBER、GROMACS、OpenMM 各自文件。各报告含电荷、几何、力场来源和可用的 QM/MM 能量指标。

[结构与切片](docs/chemistry.md) · [参数拟合](docs/fitting.md) · [拓扑和质检](docs/topology-qc.md) · [F25 验收记录](docs/validation.md)

```bash
./.venv/bin/python -m pip install --no-index --find-links downloads/wheels --no-build-isolation -e .
OPENMM_CPU_THREADS=1 ./.venv/bin/python -m unittest discover -s tests -v
```

## 从结构到可验证的生产轨迹

```bash
.venv/bin/uniprotff build input.cif --auto-param --energy-parity -o runs/my-system
.venv/bin/uniprotff simulate runs/my-system --gpu 0
.venv/bin/uniprotff trajectory-qc runs/my-system
```

`build` 默认使用 ff19SB/OPC，也接受 `--ff charmm36m` 使用 CHARMM36m 与改进 TIP3P。默认 `simulate` 运行 10 ns。锁定参数和种子后，可以重复同一命令恢复检查点。

- `--auto-param` 优先使用母力场和项目的 `parameters/catalog.json`。未收录的独立有机配体可在 ff19SB 中使用 CCD 化学图、ORCA RESP 和 AmberTools GAFF2。项目的 wwPDB 镜像可提供缺少的 CCD 条目。CHARMM 新配体使用适合该家族的已验证模板。自动量化与参数证据位于该次构建的 `auto-parameters/`。
- `--repair` 补建标准残基的缺失重原子，并为实际链断点建立母力场原生自由端。补建原子与观察坐标在准备报告中各有记录。用 `--assembly 1` 取存档的生物组装体。用 `--remove-additives` 移除常见游离结晶添加剂，或者用 `--remove-component` 与 `--keep-component` 按 CCD 标识选择。
- `--ph 5` 会用 PROPKA 预测常用可滴定残基的环境 pKa，配位证据可参与供体质子化指派。键合金属位点使用显式映射和已校验的键合参数。原生糖链及发色团的特定微态与支持范围见相应建模报告。
- `--energy-parity` 生成三种格式并把同一帧的能量分项核对加入构建验收。可以用 `energy-parity runs/my-system` 单独运行。比较口径、每个分项及容差均写入报告。
- `--metal-model 12-6-4` 选择 ff19SB/OPC 的 Li–Merz 非键金属模型。该模型默认导出 Amber 和 OpenMM，`simulate` 自动选择保留完整 C4 势的 OpenMM。相同命令验证既有检查点和分段 DCD。
- `trajectory-qc` 可复核生产时长、采样、盒子、热力统计和可用的原子映射几何指标。稳定性检查与完成 10 ns 分别记录。

详情参见 [P0/P1 使用与验证](docs/proposal-validation.md) 和 [QM 工作流](docs/qm-workflow.md)。
