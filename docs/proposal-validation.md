# P0/P1 使用与验证

## P0 快速入口

```bash
.venv/bin/uniprotff build source.cif --auto-param --repair --energy-parity -o runs/source
.venv/bin/uniprotff build source.cif --ff charmm36m --ph 5 --assembly 1 --remove-additives -o runs/assembly
.venv/bin/uniprotff simulate runs/source --gpu 0
.venv/bin/uniprotff trajectory-qc runs/source
```

构建产出 `simulation-report.json`。输入修复报告含原始作者链号、残基号及原子号。估计的环境 pKa、采用的微态、配位供体证据和新增氢均在 `protonation-report.json`。新增 OXT 使用观测羰基平面与羧基几何，避免与已观察 O 重叠。链断点当前采用相应母力场的带电自由端。`--repair` 同时记录那些起始显著异常、经最小化回到原生角度门限的观察角，保留原始和修复数值。组装体以 mmCIF 存档算子生成，默认保留结晶添加剂。明确的共价和配位连接受到保护。

新配体走本地 CCD 结构证据、ORCA 几何优化和 ESP、RESP、AmberTools 原生 GAFF2 赋型、OpenMM QC 及导出。默认 RESP 电荷使用传统气相 HF/6-31G*。有多个受验证微态、非独立组件或电子态信息不足的候选需要匹配的位点参数。CHARMM36m 可以复用项目已核验的原生模板。新 CHARMM 配体的通用 CGenFF 自动赋型待接入。

Energy Parity 使用同一坐标帧和经核对的比较口径逐项核验 Amber 26、GROMACS 2026.4、OpenMM。湿体系会在报告中注明统一的非周期比较条件、固定粒子与水虚拟位点映射。20,000 粒子及以上的隔离全配对计算优先使用项目的 Amber 26 Sander，报告标明实际 Amber 后端。生产 PME、积分器与周期长程修正应按具体引擎另行验证。

## P1 专项模型

- GFP 用两条沉积肽键把 CRO 保留在完整蛋白链中。Amber xFP 的验证状态是基态酚盐，CHARMM 的原生 CRO 是中性酚。CHARMM 的连接重命名、原生有序 impropers 和两侧 CMAP 都可在拓扑 IR 中核查。
- Amber 原生修饰库覆盖 MSE、ALY、AZF、CNX、CYF 与列入的磷酸化氨基酸。CHARMM 使用官方 D 型残基和修饰残基库。已验证 Lys–Gly 异肽键在两家族都有按源结构 SHA-256 绑定的 `lys-isopeptide` 参数项。
- 金属 12–6–4 使用 AmberTools 的 OPC Li–Merz LJ 参数、极化率及 ParmEd 的 C4 生成。保留代码可核对的单原子非键金属状态。Amber 和 OpenMM 保留同一 C4 系数。GROMACS 的标准拓扑格式需要不同表示。
- ORCA 工作流将电子态证据、标量相对论处理、构象筛选和 SCF 恢复写入结果。自动 CMAP 在原母力场和同一组映射坐标上拟合耦合残差。用于生产的参数按相应微态、网格可信度和轨迹验证分别验收。
- 建模与轨迹质检对键合金属核对固定几何，为非键配位保留距离与角度的实际分布。轨迹 Auto-QC 检查真实帧数、生产时长、压缩轨迹和检查点的校验值、有限热力统计、盒子和可定位的结构或配位几何。稳定性和采样充分性需要针对具体研究目标判断。

## 参数复用

```bash
.venv/bin/uniprotff params dms --verify
.venv/bin/uniprotff params lys-isopeptide --verify
.venv/bin/uniprotff build source.pdb --auto-param -o runs/source
```

参数目录记录母力场、水模型、适用化学态、实现来源、适用范围与产物校验值。对新模拟保留 `verification.json`、`trajectory-qc.json` 与轨迹和检查点。详见 [QM 工作流](qm-workflow.md) 和 [结构修复与质子化](structure_preparation.md)。

## 已完成的代表性生产

| 用例 | 模型 | 真实验收 |
| --- | --- | --- |
| DMS | ff19SB/OPC 自动 ORCA RESP、GAFF2；CHARMM36m/改进 TIP3P 原生 CGenFF DMSO | 两套各 10 ns、1001 帧，均通过 Energy Parity 和 Auto-QC |
| 缺原子与断点 | ff19SB/OPC，两段分别使用原生自由端 | 10 ns、1001 帧，Energy Parity 和 Auto-QC 通过 |
| 1AKI pH 5 | CHARMM36m/改进 TIP3P，PROPKA GLU35 采用 GLH，ASP52 采用 ASP | 10 ns、1001 帧，干湿体系 Energy Parity 和 Auto-QC 通过 |
| 9GXH 生物组装 1 | CHARMM36m/改进 TIP3P，去一个游离 EDO，保留沉积 K | 10 ns、1001 帧，Auto-QC 通过 |
| 全长 GFP | ff19SB/OPC 1EMA；CHARMM36m/改进 TIP3P 1C4F | 两套各 10 ns、1001 帧，均验证两个 CRO 肽键和干体系 Energy Parity，1EMA 湿体系也通过 |
| D-Ala 和 Nε-乙酰赖氨酸 | ff19SB 的原生反射 DAL；CHARMM36m 的官方 DALA/ALY | 两套各 10 ns、1001 帧，CMAP、Energy Parity 和 Auto-QC 通过 |
| ACE–ALA–NME CMAP | 真实 ORCA GFN2-xTB 4×4 扫描，导出同一函数的 24×24 运行表 | 两套各 10 ns、1001 帧，干湿体系 Energy Parity 和 Auto-QC 通过 |
| Mg²⁺ 12–6–4 | ff19SB/OPC，OpenMM 原生 C4 势 | 10 ns、1000 帧，原生 Amber 数据重读的 C4 项一致，Auto-QC 通过 |
| 2LDO 共价血红素 | ff19SB/OPC，原生还原态低自旋双 His 模板 | 10 ns、1001 帧，Auto-QC 通过，12 条共价连接全帧验收 |

13 套生产的时长、最后检查点与轨迹 SHA-256 已逐条复核。详见 [生产核验目录](../runs/proposal-p0-9xEHbE/validated-production-index.json)。报告位于 [P0/P1 构建用例](../runs/proposal-p0-9xEHbE/)、[1C4F GFP](../runs/gfp-full-1C4F-charmm36m-v2/)、[DALA/ALY](../runs/structure-preparation/native-dal-aly/) 和 [CMAP 验收](../runs/cmap-full-demo-4we5gC/portable/production-validation.json)。结构修复运行环境使用 PDBFixer 1.12.0 和 PROPKA 3.5.1。

原始 2LDO 的已知还原态可用 `build parameters/data/ppc-a-reduced-c-heme/ff19sb/r1/2ldo.cif --auto-param` 自动选中。证据绑定原始 mmCIF 的 SHA-256 和第一模型。位点资料记录六条 Cys–血红素硫醚和六条 Fe–His 共价键，以及固定 pH 7.1 质子化假设。Energy Parity 保留 PMEMD 的原始近线性角能量差，并为可重复的余弦截断差异写入诊断。

2LDO 的严格跨引擎角势检查保留超限标记。干态 PMEMD 角能差为 6.93269 kJ/mol，基于同一 RST7 的近线性余弦截断复算得到 6.93262 kJ/mol。湿态 Sander 角能差也可复现。GROMACS 和 OpenMM 的原生谐波角和同帧能量一致，采用 GROMACS 完成 10 ns。 [完整血红素建模记录](c_type_heme.md)
