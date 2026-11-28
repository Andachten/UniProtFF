# CHARMM36m 原生非标准氨基酸库

在项目安装的 CHARMM Feb26 发布版上接入 30 个内部肽链 CCD。键合参数、原子类型、电荷、CMAP、1–4 与水盐参数均来自实际使用的原生文件。结构来源校验以 wwPDB CCD 的重原子图与理想立体坐标为准。每个条目的参数文件和 CCD SHA-256 保存在案例记录中。 [CHARMM Feb26 发布页](https://mackerell.umaryland.edu/charmm_ff.shtml) · [wwPDB CCD](https://www.wwpdb.org/data/ccd)

## 覆盖与化学态

- D 型 19 个。DAL、DAR、DSG、DAS、DCY、DGN、DGL、DHI、DIL、DLE、DLY、MED、DPN、DPR、DSN、DTH、DTR、DTY、DVA。各位点使用匹配邻接类型的原生 D 型 CMAP，核对整张表满足 `E_D(φ,ψ) = E_L(−φ,−ψ)`。DPR 用独立的 CPD1。DIL 和 DTH 同时检查 β 位构型，DCY 单独使用 CCD 的 S 型 CIP 标记。
- 修饰 11 个。ALY、HYP、HZP、NLE、MLZ、MLY、M3L、ORN、F2F、OCS、SMC。HYP 和 HZP 使用各自的 4-羟基构型与原生氧原子映射。HZP 的发布拓扑在本位点定义零条 CMAP。MLZ、MLY、M3L 的原生侧链模型各带 +1 e，ALY 的乙酰胺为中性。
- 条目适用于具有两个肽键邻接的内部残基，默认 pH 7 固定化学态。DHI 缺环氢坐标时采用 CCD 对应的 DHSP（+1 e），已有环氢坐标时按 ND1/NE2 的观察位置选择 DHSD、DHSE 或 DHSP。普通 Cys 的明示二硫键由原生 DISU 补丁保留。特殊端基、修饰基团的额外共价键及兼容组合需要对应的参数和补丁。
- SAR 的 Feb26 MGY 条目说明其用途为配 AMGY/DMCT 的聚 Sar。实际组装还缺内部 N–CT2 键参数。AIB 在当前配套蛋白流中缺 CT–CT3–HA3 角项，同类型项可在独立 retinol 流中找到。两者的组装诊断保留在案例目录。磷酸化的不同电荷态需要核对各自的原生模板与质子化证据，PCA 等成环端基需要对应的端基路径。

`uniprotff._native_charmm_protein.native_charmm_residue_catalog()` 按 CCD ID 返回原生模板、化学态和适用范围。公开 `build --ff charmm36m` 使用现有的原生 CHARMM 工作流，输入可显式指定 `--protonation model`。组装保留原作者 atom ID，检查实际采用的电荷和 CMAP，并通过映射验证肽链连接。

## 同帧能量和 1–4 距离

包含全部 30 个 CCD 的组合干态通过 OpenMM 质检和 OpenMM、GROMACS、Amber 三引擎同帧对照。原始和修复版本分别保留在 `runs/ncaa-charmm-feb26/catalog/{catalog-canonical-valence,native-lj14-fixed}`。

扩展测试定位到 ParmEd 在构造临时同型 NBFIX 的两类 1–4 距离时重复换算 Å 与 nm。修复限定于原生蛋白工作流中可用发布半径证实 0.1 倍异常的同类型 LJ 1–4 对，保留已有的实际 NBFIX、显式调整、`epsilon` 和电荷项。17 个 NH1 对和 1 个 FGR1 对的发布值、Amber 原始系数、OpenMM 距离及 GROMACS 生产 TPR 均逐对核验。修复前的湿帧 Amber−OpenMM 差为 −8.6006 和 +4.7905 kJ/mol，受影响的配对分别复算得到 −8.6007 和 +4.7904 kJ/mol。`d-series` 和 `secondary` 的 `native-lj14-fixed/native-lj14-distance-audit.json` 保存精确数值。

## 三组 10 ns 生产验收

三个系统使用 CCD 重原子图与立体构型生成合成短肽，以 CHARMM 改良 TIP3P 和配套盐溶剂化。各体系通过 OpenMM 质检和三引擎同帧对照后进入 GROMACS 2026.4。以 2 fs 时间步跑满 5,000,000 步，保存 1,001 帧。独立逐位点脚本对构型符号、CCD 重原子键以及每个位点的两个肽键应用周期最小镜像检查。DHI 的生产案例为 DHSP。

| 案例 | 生产覆盖 | 粒子数 | 检查的构型中心 / 连键 | 输出位置（相对 `runs/ncaa-charmm-feb26/`） |
| --- | --- | ---: | ---: | --- |
| 多修饰短肽 | DAL、HYP、NLE、MLZ、MLY、M3L、ALY | 4,725 | 8 / 74 | `primary/native-validation/` |
| D 型短肽组合 | 上述全部 19 个 D 型 CCD | 14,439 | 21 / 188 | `d-series/native-lj14-fixed/` |
| 补充修饰短肽 | HZP、ORN、OCS、SMC、F2F | 4,187 | 6 / 52 | `secondary/native-lj14-fixed/` |

运行目录的 `md/verification.json` 保存检查点、轨迹及 TPR 哈希，`trajectory-sites/summary.json` 保存逐位点的结果。组合 `native-source-audit.json` 包含 CCD 和发布参数的哈希以及重原子图审计。
