# F25 验收

使用 F25 项目内的 ORCA 6.1.1、OpenMM 8.6.1、GROMACS 2026.4 和 Amber 26 PMEMD。验收使用合成三肽和小分子坐标。TOML 中的 HF/STO-3G 用于执行链验证，实际参数生产按母力场拟合方案选取理论水平。

## 结构与局部簇

化学回归覆盖 PDB 与 mmCIF、MSE 和其他已知化学组分、跨链二硫键、锌第一配位层、显式电子态及补氢。测试用三肽中间 Ala 的 QM 簇为 22 原子，含 ACE/NME，并保留源原子和封端的双向定位。未知组件可提供本地 CCD、参考 SMILES、化学覆写和相应的力场模板。

## 量化与拟合

实测 ORCA 原生 GFN2-xTB、Hessian、点阵 ESP、两个构象各八个角度的完整数据，以及从已经收敛的三肽优化坐标重新启动频率计算。Slurm 提交账本和重新附着在 F25 用调度器模拟测试并执行了真实 ORCA 批处理脚本。

拟合用真实 ORCA Hessian、ESP 和二面角数据检查单位与几何映射。周期 CMAP、CHARMM 水相互作用和 Native CGenFF 配对项另有数值回归。Amber RESP 对照检查各封端净电荷及骨架锚点。CHARMM 校准输入声明使用 CHARMM 改进 TIP3P。

## 两个母力场的体系

| 算例 | 水模型 | 水的位点定义 | 电荷 | 动力学检查 |
| --- | --- | --- | --- | --- |
| ff19SB 三肽 | 四位点 OPC | 三个有质量位点和一个虚拟位点 | 约 0 e | OpenMM 最小化和短 NVT |
| CHARMM36m 三肽 | CHARMM 改进三位点 TIP3P | 三个位点，氢带 LJ 参数 | 约 0 e | OpenMM 最小化和短 NVT |

GROMACS 2026.4 和 Amber 26 PMEMD 分别读取了两套体系的导出文件，执行五步最小化并写出坐标。两个母力场的短程势能项也有引擎格式回读的数值回归。CHARMM 参数用 CHAMBER prmtop 表示，保留对三种引擎共同适用的原生作用项。

## 糖基化建链与生产

从 1BLF 的沉积 N 糖基片段和 6H0B 的 O 糖基肽段验证构建。1BLF 片段保留 Asn–GlcNAc 和五条糖间键。6H0B 的 Thr–GalNAc 使用坐标支持的 α 构型，装配报告保存残基名称提示 β 型的差异。 [RCSB 1BLF](https://www.rcsb.org/structure/1BLF) · [RCSB 6H0B](https://www.rcsb.org/structure/6H0B)

| 沉积片段 | 力场和水模型 | 生产 | 糖键逐帧长度 |
| --- | --- | --- | --- |
| 1BLF N 糖基 | ff19SB、GLYCAM06j-1、OPC | 10 ns，1001 帧 | 1.36–1.58 Å |
| 1BLF N 糖基 | CHARMM36m 糖肽补丁、改进 TIP3P | 10 ns，1001 帧 | 1.31–1.53 Å |
| 6H0B O 糖基 | ff19SB、GLYCAM06j-1、OPC | 10 ns，1001 帧 | 1.36–1.57 Å |
| 6H0B O 糖基 | CHARMM36m 糖肽补丁、改进 TIP3P | 10 ns，1001 帧 | 1.32–1.49 Å |

生产使用 GROMACS 2026.4。每套体系均逐对核验 GROMACS 和原生模型的 1–4 电荷乘积、LJ 参数，并用 Amber 26 读取导出、执行五步最小化。完整 1BLF 在移除糖间 struct_conn 行后，从分支表恢复了七条糖间键。

逐帧检查记录、检查点与轨迹校验值见 F25 的 runs/glycosylation-native-XKpbsp/glycosylation-validation.json。已模拟的是沉积糖基片段。完整条目中的金属配位和其他组分需要联合参数化。

## 硫酸化糖胺聚糖

用 CHARMM36m 原生糖参数与改进 TIP3P 完成 1AXM G 链五糖的 10 ns GROMACS 2026.4 生产。溶质电荷为 −10 e，水盒含 14 个 Na⁺ 与 4 个 Cl⁻，全体系中性。检查了全部 1001 帧的 4 条糖间键和 8 条硫酸基连接，覆盖 3 处 N-、3 处 6-O- 与 2 处 2-O-硫酸化。Amber 26 读取 CHAMBER 导出并完成五步最小化。 [RCSB 1AXM](https://www.rcsb.org/structure/1AXM)

独立使用完整 1HPN 模型 1 的十二糖通过干体系构建和质检，核对了 11 条糖间键、18 处硫酸化以及 −24 e 溶质净电荷。完整 1AXM 的 I 链 IDS 5 在 C1 的沉积几何与 CCD 定义相冲突，装配会报告该位点。 [RCSB 1HPN](https://www.rcsb.org/structure/1HPN)

逐键统计与轨迹、检查点校验值见 F25 的 runs/heparan-sulfate-check-BkMkN6/heparan-sulfate-validation.json。

### ff19SB / GLYCAM06j-1

| 沉积模型 | 糖链净电荷 | 逐帧检查的连接 | GROMACS 2026.4 生产 |
| --- | ---: | --- | --- |
| 1AXM G 链五糖 | −10 e | 4 条糖间键，8 处硫酸化 | 10 ns，1001 帧 |
| 1HPN 完整十二糖，模型 1 | −24 e | 11 条糖间键，18 处硫酸化 | 10 ns，1001 帧 |

两套体系均使用四位点 OPC、对应离子和原生 GLYCAM 1–4 参数。Amber 26 读取导出的 prmtop 并完成五步最小化。另用 1BFB A 链 22–28 位的实验接触肽段和 B 链支持的硫酸化三糖验证混合拓扑，GROMACS 编译保留蛋白 CMAP 和 0.833333、1.0 两种 1–4 静电缩放。 [RCSB 1AXM](https://www.rcsb.org/structure/1AXM) · [RCSB 1HPN](https://www.rcsb.org/structure/1HPN) · [RCSB 1BFB](https://www.rcsb.org/structure/1BFB)

原生参数和生产证据可在项目参数目录用 params 1axm-sulfated-gag --verify 和 params 1hpn-sulfated-gag --verify 查询。F25 验收报告在 runs/glycam-sulfated-native-I8uIsl/glycam-sulfated-validation.json。

## 复核

```bash
cd /home/b208/large_data/zb/design/UniProtFF
export UNIPROTFF_ORCA="$PWD/.local/orca-6.1.1/orca"
OPENMM_CPU_THREADS=1 ./.venv/bin/python -m unittest discover -s tests -v
OPENMM_CPU_THREADS=1 ./.venv/bin/uniprotff pipeline examples/ff19sb-smoke.toml \
  --output-dir runs/ff19sb-reproduction
OPENMM_CPU_THREADS=1 ./.venv/bin/uniprotff pipeline examples/charmm36m-smoke.toml \
  --output-dir runs/charmm36m-reproduction
```

验收文件保存在 `runs/proposal-validation/`，包括各体系的参数、`qc/qc-report.json`、`exports/topology-ir.json` 和引擎日志。较大体系使用配置中相应的原子上限、理论水平、匹配的化学组件和力场模板。模拟报告中的短 NVT 是验收阶段，生产平衡计划由实际体系决定。
