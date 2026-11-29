# QM 自动决策与拟合诊断

QM 工作流由 ORCA 调度。项目根据原子组成、电荷、配位和相对论方案选择默认基组。常规结构使用 def2-SVP，金属配位使用 def2-TZVP，负电簇配扩散函数。重元素的作业清单保留 ECP 或全电子标量相对论方式。每一步的实际输入、收敛证据和结果校验值写入作业目录。

运行和复用量化结果时，程序核对 ORCA 版本、实际驱动程序及转换器的 SHA-256。ESP 作业还记录 orca_vpot 的哈希。同一构建搬迁目录后可以复用。切换到不同构建时，已绑定的 QM 或流水线目录会提示使用新输出目录。独立作业的历史结果若缺少软件指纹，会重新计算并保留旧报告，以便追溯。

## 构象预筛与计算恢复

ORCA 原生 GFN2-xTB 先优化候选几何。适用于中性闭壳层的 H、C、N、O、F、S、Cl 小分子时，项目可再运行 TorchANI ANI-2x 的八模型集合。程序交错两种排序的候选，保留各自排名与集合分散度。正式参数拟合读取后续 ORCA 优化、频率、ESP 与扫描证据。依赖缺失、镜像暂不可用或超出模型化学域时，报告给出原因，工作流继续使用可用的 xTB 结果。ANI-2x 权重来自发布者的 Hugging Face 模型，下载默认使用 HF-Mirror，PyTorch 与模型均保存在项目目录。

F25 的 CPU 环境使用已安装的 TorchANI 2.15.1 和相容的 PyTorch 2.13.0+cpu。新环境可先把相容的官方 CPU wheel 放在 downloads 中，再用清华源安装项目的 mlip 可选组。记录位于 ani2x-screening.json，包含模型及权重 SHA-256。

当 ORCA 日志确认电子 SCF 不收敛时，自动在独立尝试目录使用 SlowConv，再尝试 TRAH。两种策略保留理论级别、净电荷和自旋。attempt.json 记录触发尝试、有效输入和校验值。频率阶段可从通过几何验收的优化结构继续。

## 主链 CMAP

具有映射 phi 和 psi 的非标准肽主链默认计算 12×12 耦合松弛网格。标准氨基酸沿用母力场的主链参数。需要显式扫描时，工作流 TOML 的 quantum.cmap_points 可设为每轴至少 4 点，设为 0 可关闭。网格以最接近量化最低点的角度开始，按周期覆盖。程序核对逐点收敛、坐标、原子顺序、实际二面角、共价键长和可判定的 Cα 手性。若扫描点破坏共价连通，程序用邻近通过验收的构象重试独立约束优化并保存初始问题、尝试和恢复后的覆盖率。仅完整通过化学结构验收的网格用于参数导出。

同一组量化坐标会在选定母力场上逐帧求能量。基线排除将被替换的 CMAP，保留 1–4、独立扭转和其余原生 CMAP。ff19SB/OPC 与 CHARMM36m/改进 TIP3P 各自拟合和导出。原采样分辨率保留在拟合报告。装配把连续周期双三次函数制成三引擎通用的 24×24 表，原节点为其约数时保留原函数。非约数网格在两份表的样点与中点实测重制表误差，超过 0.02 kJ/mol 时停止装配并报告偏差。重制表沿用实测量化网格的拟合函数，证据中的实际量化采样点数照原样记录。

## 金属电子态

程序在 qm-electronic-state.json 记录氧化态来源、名义 d 电子数、配位几何、候选多重度和整簇电子数。PDBx/mmCIF 原子和 CCD 的形式电荷、配位结构、实验文献都是不同强度的证据。存在同电荷的单中心自旋候选时，程序用一致的几何和理论级别比较垂直能量，保存各次实际收敛和可读的 S²。氧化态证据不足、金属间有自旋耦合或候选态仍未确定时，工作流会记录所缺证据并保留已完成结果。

## 拟合可信度

patch.json 的 diagnostics.quality 报告目标覆盖、Hessian 极小值、电荷约束、设计矩阵条件数、相对能误差和 CMAP 网格质量。多构象 ESP 与同一键轴的多构象扫描会计算真实的留一重拟合误差。只有一个构象时，状态明确列为缺少留出构象。参考原生参数、训练样本拟合和独立验证各有独立记录。

[ORCA 6.1 收敛说明](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html) · [ORCA 6.1 松弛扫描](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_scans.html) · [TorchANI 模型文档](https://aiqm.github.io/torchani/api_autogen/torchani.models.html) · [PDBx/mmCIF 形式电荷](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v5_next.dic/Items/_atom_site.pdbx_formal_charge.html)
