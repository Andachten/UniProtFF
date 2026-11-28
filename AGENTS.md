# UniProtFF 开发约定

## 提案与开发位置

- 在 F25 的 `/home/b208/large_data/zb/design/UniProtFF` 开发、运行和验证项目。本文中的相对路径以该项目根目录为基准。
- 开发前阅读 [docs/proposal.md](docs/proposal.md)。提案覆盖结构解析与化学感知、拓扑切片与封端映射、QM/MLIP 调度、力场参数拟合、多引擎拓扑导出和自动质检。

## 量化计算与代码组织

- 使用 ORCA 作为量子化学计算后端，承担几何优化、Hessian 和频率计算、静电势计算及二面角扫描。优先复用 F25 上已有的 ORCA 安装，并通过项目或作业配置提供可执行文件路径。
- 模拟引擎使用 GROMACS **2026.4** 和 **Amber 26**。从官方发布源取得并核对版本。Amber 26 按官方许可流程取得。
- ff19SB 默认配四位点 OPC 及配套离子参数，CHARMM36m 默认配 CHARMM 改进 TIP3P 及配套离子和 NBFIX。保留各自原生的 1–4、CMAP 等势能定义，在导出和质检报告中记录实际使用的力场文件与水模型。
- 采用 Python `src` 布局。以 `pyproject.toml` 声明包及其依赖，源码放在 `src/uniprotff/`，测试放在 `tests/`，项目文档放在 `docs/`。按提案中的职责组织模块。
- 优先通过成熟第三方库的公开接口复用已有能力。例如，根据目标引擎使用 ParmEd 或 OpenFF Interchange 处理拓扑转换，使用 OpenMM 执行质检。项目代码集中于工作流编排、原子映射、力场规则与结果溯源。

## 参数目录和元素覆盖

- 在 parameters/catalog.json 统一登记可复用参数。每个力场家族单独记录化学态、电荷、实际水模型、适用结构或组分、参数文件的 SHA-256、来源和验收证据。
- 重元素的 ORCA 计算采用经核对的标量相对论 ECP 或全电子 X2C、DKH、ZORA 与配套基组。为参数保存电子态、氧化态、配位、自旋及方法。需要自旋–轨道耦合时，记录相应的独立电子结构证据。
- PDB 元素覆盖从已发布 CCD 和实验坐标核对。把坐标确认、物理模型与 10 ns 生产验收分别记录。生产记录保留可核验的输入、检查点与轨迹校验值。

## 项目环境

- Python 依赖尽量安装在项目根目录的 `./.venv` 中。需要创建环境时使用 `python3 -m venv .venv`，安装、测试和运行时优先使用 `./.venv/bin/python`。
- 需要额外工具或二进制依赖时，优先使用服务器已有的可用版本，或安装到项目内的独立目录。缓存、构建和计算产物也尽量存放在项目范围内。
- 除指定版本外，使用兼容当前项目及平台的最新正式版。安装包留在 `downloads/`，独立工具安装在 `.local/` 的版本目录中。
- 将安装和配置限定在项目或当前进程内，避免使用 `sudo`、全局安装或修改系统 Python、shell 初始化文件及全局 Git、pip 配置。

## 依赖来源与镜像

- **GitHub**：HTTPS 无法连接时，使用 SSH 地址 `git@github.com:<owner>/<repo>.git`，在当前操作或当前项目中指定远程地址。
- **Hugging Face**：下载模型或数据集时使用国内镜像，默认在当前运行命令中设置 `HF_ENDPOINT=https://hf-mirror.com`。可通过 `HF_HOME="$PWD/.cache/huggingface"` 将缓存留在项目内。[HF-Mirror](https://hf-mirror.com/)
- **PyPI**：使用清华大学开源软件镜像站，通过单次命令指定索引，例如 `./.venv/bin/python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ <包名>`。[清华 PyPI 镜像说明](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

## 自动建模与生产验收

- 保持 CLI 的默认流程简洁。程序优先复用母力场与本地已验证的参数，再依据结构证据选择可接受的 ORCA 方法、基组与电荷拟合。报告中记下选择和证据。
- 为原子修复、组装及共价建连保留可追溯的一对一作者原子映射。区分观察坐标、补建坐标、化学态决策及参数的适用范围。
- 新参数或新引擎导出需要核对同一帧的可比较单点能量分项。保持原生 1–4、CMAP、虚拟点和金属势，验证可表示的引擎和水模型。
- 新代表体系的 10 ns 生产验收以实际轨迹、最终检查点、采样和 Auto-QC 为准。正在运行及未通过的实验记录相应状态与原因。
