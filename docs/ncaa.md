# 非标准氨基酸

在 F25 的项目根目录运行同一套命令。输入保留 wwPDB CCD 残基名、作者链与编号，并提供可见的肽主链。

~~~bash
./.venv/bin/uniprotff ncaa
./.venv/bin/uniprotff ncaa HYP --verify
./.venv/bin/uniprotff ncaa DIL --ff ff19sb --json
./.venv/bin/uniprotff build peptide.cif --ff charmm36m --repair --energy-parity -o runs/peptide
./.venv/bin/uniprotff simulate runs/peptide --gpu 0 --ns 10
~~~

查询报告给出母力场、水模型、原生残基和位点范围。结构内匹配到的注册残基由 build 自动装配。--verify 校验统一参数表中的文件 SHA-256 和实际生产时长。侧链化学态、输入与位点报告可通过对应的 params ID --verify 查到。

## 参数与适用位置

| 母力场 | 已注册的肽残基 | 装配规则 |
| --- | --- | --- |
| ff19SB / OPC | 19 种标准手性氨基酸的 D 对映体，以及 4CF、4II、ALY、HYP、MSE、PTR、SEP、TPO | D 系列复用原生母体参数，支持链内、N 端和 C 端肽位点。链内 D 中心采用母体 24×24 CMAP 的双轴反射。8 个修饰模板使用 AmberTools 26，标准 pH 的链内位点经过验收 |
| CHARMM36m / CHARMM 改良 TIP3P | 19 种 D 对映体，以及 ALY、F2F、HYP、HZP、M3L、MLY、MLZ、NLE、OCS、ORN、SMC | 使用 Feb26 原生蛋白、D 型和修饰残基发行文件，覆盖 pH 7 的链内位点。保留发布的 CMAP、NBFIX、1–4 项及不正二面角 |

D 系列 CCD 是 DAL、DAR、DAS、DCY、DGL、DGN、DHI、DIL、DLE、DLY、DPN、DPR、DSG、DSN、DTH、DTR、DTY、DVA、MED。DIL 和 DTH 同时验证 Cα 和 Cβ。DHI 无明确环上氢时，CHARMM36m 选用 CCD 的咪唑鎓 DHSP，已观测的 HD1 或 HE2 可指定对应中性变体。ff19SB 根据母体组氨酸的质子化规则选择，已验证默认 pH 7 模型中的 HIE。

AmberTools 的 4II 与 4CF 分别映射到内部 AZF 与 CYF。沉积结构的 CCD AZF、CYF、CNX、S1P、T1P、Y1P 按其独立的化学身份解析。ff19SB 的 SEP、TPO 和 PTR 模板侧链采用二负电荷。

两套母力场独立保留水、离子和 1–4 约定。对于带有原生零能、零周期扭转记录的 Amber 拓扑，三引擎单点自动使用 Amber 26 Sander 作为 Amber 后端。报告保留原始比较阈值。接近直线的键角可能触发 Amber 内核的余弦截断，相关单点报告保留实际差异与诊断。 [wwPDB CCD](https://www.wwpdb.org/data/ccd) · [Amber ff19SB](https://doi.org/10.1021/acs.jctc.9b00591) · [CHARMM 官方参数发行](https://mackerell.umaryland.edu/charmm_ff.shtml)

## 缺失重原子

MSE、DAL、ALY 和 HYP 的局部重原子可用 --repair 修复。程序使用 CCD 理想坐标、至少三个非共线锚点、局部键图和手性筛选，按 altloc 处理并保留已观测坐标。缺失整残基、锚点不足或沉积的共价及配位端点缺失时，准备报告会给出原因。额外的 CCD 数据可用 --ccd PATH 传入。

留一原子验证覆盖 MSE 的 SE、DAL 的 CB、ALY 的 CH3 和 OH，以及 1CAG HYP 的 OD1。补建位置距留出的参照为 0.076–0.210 Å。修复后的 DAL/ALY CHARMM36m、1CAG HYP ff19SB，以及含补建 MSE 硒的混合 ff19SB 肽均有实际生产与位点审计。 [1CAG 实验结构](https://www.rcsb.org/structure/1CAG)

注册范围暂以普通肽键和已经验证的原生补丁为主。新共价连接、糖链或金属组合、其他修饰末端和缺失整段序列需要相应的结构和参数证据。当前 CHARMM 发行组合中的 SAR 和 AIB 仍有待补齐的原生参数项。

## 生产证据

下表的 9 组模型均用 GROMACS 2026.4 实际执行 5,000,000 步生产。各组保存 1001 帧和 10,000 ps 的检查点，完成 Auto-QC 与 OpenMM、GROMACS、Amber 26 同帧单点检查。采样区间按生产分析的轨迹、能量、检查点和 TPR 文件 SHA-256 复核。合成短肽可在同一个生产体系验证多个已注册残基。

| 体系 | 统一参数表中的证据 |
| --- | --- |
| ff19SB D/L 肽、全 D 肽及额外 D 型双肽 | ncaa-amber-d-mixed、ncaa-amber-d-all、ncaa-amber-d-remaining |
| ff19SB D-Ala 与 8 个原生修饰位点同链 | ncaa-amber-native-mixed |
| CHARMM36m 全 19 种 D 型及两组其他原生修饰肽 | ncaa-charmm-native-d、ncaa-charmm-native-primary、ncaa-charmm-native-secondary |
| 修复后的 1CAG HYP 与 CHARMM36m DAL/ALY | ncaa-repair-hyp、ncaa-repair-charmm |

Amber 混合肽用反射的前体模板生成 D 位点缺少的氢。预生产 QC 检查最小化与短平衡后的手性，随后逐帧检查同一体系的 9 个特殊位点。F25 的 runs/ncaa-verification/summary.json 汇总每组运行和逐码覆盖。原始模型、重新计算的位点报告与源模板审计可从参数表追溯。
