# 核酸与蛋白–DNA 适配体实测案例

F25 的 `runs/special-advanced-10ns/` 保存输入、原生力场来源、模型补齐、短程质检和 GROMACS 导出。三组案例用于验证核酸与共存分子的原子映射、端基化学、溶剂化和引擎兼容性。

## 1BNA 双链 B-DNA

1BNA 的两条 12-mer 和 80 个原始晶体水均进入模型。Amber 家族使用 OL21 核酸参数和 OPC，CHARMM 家族使用原生 CHARMM36 核酸参数和改良 TIP3P。两套 DNA 干模型净电荷均为 −22e。CHARMM 将 DNA 胸苷指派到 `THY-DEOX_0`，并依实际 5′/3′ 连键选择 `DEO5TER` 和 `3TER_1`。新补核酸氢先按各自原生力场优化，保留实验重原子坐标。 [RCSB 1BNA](https://www.rcsb.org/structure/1BNA) · [OL 核酸力场](https://kfc.upol.cz/ff_ol/downloads.php)

| 目录 | 含水体系粒子数 |
| --- | ---: |
| `1bna/ff19sb/exports/` | 23682 |
| `1bna/charmm36m/exports/` | 18413 |

## 6GZR RNA 与 5-TAMRA

取 6GZR 的 NMR **模型 1**。模型包含全长 48 nt TMR3_48nt RNA（1546 个原子）与独立的 `FH8`（32 个重原子、21 个氢）。CCD 游离酸中有两个额外羧酸氢。依据原文的羧酸盐解释和原始原子组成，将染料建为开环、双羧酸盐的 −1e 状态。使用 ORCA 6.1.1 HF/6-31G* 的静电势进行受约束单构象 RESP 拟合，沿用 AmberTools 26 GAFF2 的键合和 Lennard–Jones 参数。电荷与源坐标顺序、等价约束和导出的原生拓扑均在 `6gzr/fh8/`。 [RCSB 6GZR](https://www.rcsb.org/structure/6GZR) · [FH8 CCD](https://www.rcsb.org/ligand/FH8) · [沉积者的结构研究](https://doi.org/10.1093/nar/gkz1113)

G1 的实验 `P/OP1/OP2/O5′` 坐标保留。缺失的第三个末端磷酸氧、该氧上的氢，以及 C48 的 3′ 端氢，按发布库使用单质子化的 5′ 单磷酸和 3′ 羟基。Amber 引用 `terminal_monophosphate.lib`，CHARMM 使用 `GUA-5PHO_0` 并对齐实际终端外部键数。完整 RNA 和 FH8 的溶质电荷为 −49e。末端质子态属于模型设定，沉积的首端重原子坐标提供成键实验依据。`6gzr/source/charmm-terminal-source-audit.json` 逐原子确认补齐后保留全部 1599 个实验坐标。 [AmberTools](https://ambermd.org/AmberTools.php) · [CHARMM 发布库](https://mackerell.umaryland.edu/charmm_ff.shtml)

Amber 原生质子化模型的首轮测试中，羟基氢与邻近未质子化氧的距离缩短至 0.601 Å。恢复旧端基库遗漏的 O–H 约束后，按已发表的含氢磷酸根方案调整三项局部角的刚度。`P–OP3–HOP3`、`OP1–P–OP3` 与 `OP2–P–OP3` 从 45 增至 90 kcal mol⁻¹ rad⁻²。原生平衡角、键长、电荷和 LJ 均保留。33007 粒子的 Amber 模型通过原质量门限，25 步 GROMACS 末端的 O–H 为 0.959 Å，同一氢与另外两个磷酸氧相距 3.155 Å 和 2.439 Å。 [磷酸根角项方法，§2.2.2](https://refubium.fu-berlin.de/handle/fub188/1046)

| 体系组成 | Amber 家族 | CHARMM 家族混合验证 |
| --- | --- | --- |
| RNA | 原生 OL3 | 原生 CHARMM36 核酸 |
| FH8 | GAFF2 与 ORCA RESP | 同一独立 GAFF2 与 ORCA RESP |
| 水与离子 | OPC 与配套 K⁺/Cl⁻ | 改良 TIP3P 与配套 K⁺/Cl⁻ |
| FH8 内部 1–4 | 库原生静电乘 1/1.2，LJ 乘 1/2 | 对同一原生 1–4 项以显式参数编码 |
| RNA–FH8 普通非键作用 | Lorentz–Berthelot | Lorentz–Berthelot |

混合模型的 CHARMM RNA 保留原生静电与 1–4 LJ 条目。FH8 采用单独的 1–4 例外项。跨组分相互作用使用 σ 算术平均、ε 几何平均与各原子电荷，CHARMM 本身的 NBFIX 保持适用。`mixed-forcefield-audit.json` 记录逐项比较。GROMACS 使用 `[ pairs ]` 的函数类型 2 明确存储 FH8 的静电缩放、原子电荷和 LJ 数值。 [GROMACS 2026.4 拓扑格式](https://manual.gromacs.org/current/reference-manual/topologies/topology-file-formats.html)

FH8 的通用 ffxml 组合路径曾少编译 12 个周期扭转项。研究脚本按原子名和 AmberTools `ligand.parm7` 恢复全部 151 项周期扭转，其中 128 项为 proper，23 项为 improper。保留原 56 个键长项和 94 个键角项。在实验坐标与三组确定性扰动坐标上，混合输入的 FH8 纯键合能与原生输入的最大误差为 (4.55 × 10⁻¹³) kJ/mol，力的最大笛卡尔分量误差为 (5.46 × 10⁻¹²) kJ mol⁻¹ nm⁻¹。两次 OpenMM 数值结果保存在 `fh8-bonded-audit-before.json` 和 `fh8-bonded-audit.json`。

常规 `6gzr/charmm36m/exports/` 使用 CPU OpenMM 复验，含 43886 个粒子和 7.73316 nm 立方盒。从同一实验输入独立运行的 `6gzr/charmm36m-opencl/` 采用 OpenCL 混合精度。两套都以 650 步上限最小化并运行 100 步 OpenMM NVT，再经 GROMACS 2026.4 的 25 步预检。在预检起点与终点，直接重算编译 TPR 的周期扭转、Coulomb-14 和 LJ-14 能量。4050 个 1–4 项包括 3934 个原生 RNA 项和 116 个显式 FH8 项，两套复验中上述各项总能量与 OpenMM 的最大绝对差分别为 0.01199 和 0.01623 kJ/mol。`gromacs-14-audit/exact-14-report.json` 保留每帧数值与 TPR 哈希。

## 9GXH Nb55、TBA DNA 与钾

选用 1.90 Å 晶体的作者组装 1。体系包含沉积的 116 个可观测 Nb55 残基、全 15-mer TBA、两处原始钾、原始水和晶体乙二醇。PDBFixer 1.12.0 补齐 A:GLN1、A:HIS116 上的缺失重原子及 C 端 OXT，10 个新增重原子的身份记录在 `9gxh/source/protein-completion.json`。参考构建序列中未观测的末端残基按沉积已解析范围处理。CHARMM 的乙二醇使用官方 `EGLY`，Amber 的乙二醇使用独立 GAFF2 与 ORCA RESP。 [RCSB 9GXH](https://www.rcsb.org/structure/9GXH) · [原始结构研究](https://doi.org/10.1093/nar/gkaf453)

G4 通道内 K⁺ 的八个鸟嘌呤 O6 接触用于结构几何质检。表面 K⁺ 的两处实验水接触与距离变化另有数值记录，允许溶液中的水合交换。两处实验 K⁺ 均使用原生非键模型，结构配位通过元数据保留。

两套体系均通过 OpenMM 质量门槛、GROMACS 2026.4 预处理和 25 步检查。OpenMM 中通道 K⁺ 配位距离最大变化为 0.175 Å（Amber）和 0.179 Å（CHARMM）。

| 目录 | 含水体系粒子数 | 盒边长 |
| --- | ---: | ---: |
| `9gxh/ff19sb/exports/` | 50425 | 7.38927 nm |
| `9gxh/charmm36m/exports/` | 38431 | 7.38964 nm |

## 验证与复现入口

`prepare_advanced.py`、`native_amber_nucleic.py`、`6gzr/charmm_6gzr.py` 与各案例的原生参数生成脚本保存在运行目录。`qc/qc-report.json` 保存 OpenMM 门限和通过状态，`gromacs-preflight/` 保存 GROMACS 2026.4 的 `grompp -maxwarn 0` 与 25 步预检。每套 `exports/` 中的 `export-report.json` 指向 `system.top`、`system.itp` 和 `system.gro`。6GZR 的报告还记录 GROMACS `constraints = h-bonds` 与从 Amber 原生键长恢复的端基约束。

`tests/test_nucleic_topology.py` 覆盖 CHARMM 标准胸苷、5′ 单磷酸局部端口与全链电荷、同作者链号的离子后缀，以及保持观测坐标的新增氢优化。F25 的 `unittest discover -s tests` 运行 57 项测试，51 项通过，6 项按已有条件跳过。
