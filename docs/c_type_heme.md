# Cys 硫醚连结的原生 c 型血红素模板

## 结构与状态证据

使用土壤微生物 PpcA 的 2LDO 模型 1。原研究确定 NMR 样品为全还原态，沉积条件为 pH 7.1、298 K。三个 HEC 均有两条沉积 Cys–S–C 硫醚键和两条 His NE2–Fe 轴向配位。模型选用相应的低自旋 Fe(II) 电子状态，三个血红素和完整 71 残基蛋白均进入模型。 [2LDO 沉积条目](https://www.rcsb.org/structure/2LDO) · [原始 NMR 研究](https://doi.org/10.1042/BJ20111103)

`uniprotff.c_type_heme.assemble_c_type_heme_amber()` 适用于明示 CAB/CAC–Cys 硫醚与双 His NE2 配位的单链输入。模板要求填写有据可查的 `oxidation_evidence`，按沉积化学键和 Cys–X–X–Cys–His 序列定位近端 His。1HRC 提供 His/Met 轴向配位的回归用例，用于核查模板的适用范围。 [1HRC](https://www.rcsb.org/structure/1HRC)

## 母力场与原子映射

AmberTools 26 随附的 Guberman-Pfeffer 还原态 `Guberman_Reduced_HisHisLigated_c-heme.lib/.frcmod` 与作者 BioDC V2.2 对应文件的 SHA-256 一致。HCR 和两类轴向 His 的原子、电荷与键力常数来自这套发布参数。CYO 主链和 PRN 的羧酸盐来自官方 Amber `conste`，发布方的 `constph` 补齐 PRN 的既有角项。蛋白使用 ff19SB，溶剂使用 OPC。每个去质子化 PRN 保留原生的四个零电荷、零 LJ dummy 粒子。 [BioDC 论文](https://doi.org/10.1002/pro.5113) · [BioDC V2.2 发布](https://github.com/Mag14011/BioDC/releases/tag/V2.2) · [AmberTools ProPrep](https://pmc.ncbi.nlm.nih.gov/articles/PMC13001494/)

六个 Cys 侧链原子组进入对应 HCR 的原生原子槽，仍通过 CYO 与原蛋白主链连接。LEaP 保留六条硫醚和六条轴向配位的原生键项与零 1–2 静电/LJ 例外。保留 664 个重原子和 522 个沉积氢。选用 pH 7.1 的固定电荷模型时移除十个作为 NMR 模型原子提供的 Glu/Asp 羧酸氢，单独记录其坐标。末端 Lys71 补一个 OXT。LEaP 新产生的 H 在冻结所有沉积坐标时按相同原生势优化后再进入全体系 QC。

## 验收与复现

案例目录为 `runs/structure-preparation/cys-covalent-heme/2ldo/`。原始坐标为 `source/2ldo.cif`，`native/c-heme-preparation.json` 保存坐标映射、参数哈希与 12 条沉积连接对应的原生力常数。`prepare_2ldo.py` 保存完整构建与质检入口。所用 OPC 体系以 0.10 mol/L 为加盐目标，共有 22,795 个粒子，盒长为 6.21739 × 5.68846 × 6.47251 nm。该体系通过 OpenMM 质检、GROMACS `grompp -maxwarn 0` 和 25 步预检。

用两个独立坐标帧核对 10 ns 生产实际使用的 GROMACS TPR，3,616 项非零原生 1–4 相互作用的总能量相符。LJ 和静电两项的最大绝对差分别为 0.00098 和 0.01743 kJ/mol。核对脚本 `audit_2ldo_pairs.py --production-tpr` 和结果 `ff19sb/production-14-audit/report.json` 与案例一同保存。

同一干态坐标的角能在 OpenMM、GROMACS 和 Amber 26 PMEMD 中分别为 2533.0093、2533.0000、2539.9420 kJ/mol。隔离 Fe 为中心的 45 个角重算，PMEMD 将接近线性的角的余弦限制在 ±0.999，按这一规则重算可解释实测差值 6.9327 kJ/mol。三引擎对照中的角能和总能量门槛仍记录为未通过。GROMACS 生产采用发布参数定义的谐和角势，与 OpenMM 的角能计算一致。 [三引擎原报告](../runs/proposal-p0-9xEHbE/2ldo-cli-dry/energy-parity/energy-parity.json)

## 10 ns 生产验证

GROMACS 2026.4 使用 2 fs 时间步完成 5,000,000 步。核验到 10,000 ps 的末帧和 1,001 帧真实轨迹，轨迹整体质检通过，平均温度 300.149 K。`ff19sb/md/verification.json` 记录步数、轨迹哈希和质检入口。

`check_2ldo_trajectory.py` 根据沉积到生产的原子映射，对 1,001 帧逐帧应用周期最小镜像。六条 Cys–S–C 键的全程距离为 1.676–1.948 Å，六条轴向 His NE2–Fe 配位为 1.816–2.374 Å，均通过原生平衡距离 ±25% 的连接连续性检查。三个血红素的双 His 轴角中位数为 177.48–177.65°。`ff19sb/trajectory-sites/summary.json` 保存每一条连接的极值、原始标识和映射哈希。
