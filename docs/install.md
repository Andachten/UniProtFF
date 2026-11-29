# 安装与迁移

## 安装

在自己管理的 Python 3.12 或更新的环境中从 PyPI 安装。在 F25 上以 Linux x86_64 和 CPython 3.14 验证。

```bash
python -m pip install uniprotff
uniprotff --version
uniprotff config
uniprotff doctor --verify
```

如果已经下载发行 wheel，可用 `python -m pip install PATH_TO_WHEEL` 安装本体。需要使用国内镜像时，在单次 pip 命令中加入 `-i https://pypi.tuna.tsinghua.edu.cn/simple/`。从源码检出后，可以在项目根目录用 `python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ .` 安装。同一个环境也可使用 `python -m uniprotff` 启动命令。

## 配置外部程序

```bash
uniprotff config
uniprotff config show
```

向导会显示从项目或 `PATH` 识别的路径，并提示需要的是可执行文件还是目录。用不到的项目可以按回车跳过，输入 `-` 可清除已保存的路径。GROMACS 会核对 2026.4 版本，ORCA 会核对同目录的 `orca_2json`，PSFGen 会试导入。普通结构查看和 OpenMM 装配可以直接使用 Python 环境。

也能用子命令只设置所需程序，适合远程服务器和批处理。

```bash
uniprotff config set gromacs /path/to/gromacs-2026.4/bin/gmx
uniprotff config set orca /path/to/orca/orca
uniprotff config show --json
uniprotff doctor --require gromacs --require orca
uniprotff config unset orca
```

| `config set` 的名称 | 输入 | 环境变量 |
| --- | --- | --- |
| `gromacs` | GROMACS 2026.4 的 `gmx`。需要 `--gpu` 时选支持 GPU 的构建 | `UNIPROTFF_GMX` |
| `orca` | ORCA 可执行文件，旁边应有 `orca_2json` | `UNIPROTFF_ORCA` |
| `amber` | 用于能量对照的 Amber 26 `pmemd` 可执行文件 | `UNIPROTFF_PMEMD` |
| `ambertools` | 含 `bin/tleap`、`cpptraj`、`antechamber` 和 `parmchk2` 的 AmberTools 26 安装目录 | `UNIPROTFF_AMBERTOOLS_HOME` |
| `charmm-toppar` | CHARMM `toppar` 参数目录 | `UNIPROTFF_CHARMM_TOPPAR` |
| `psfgen` | 能导入 PSFGen 的 Python 可执行文件 | `UNIPROTFF_PSFGEN_PYTHON` |
| `ccd` | 自定义化学组分库 CIF 文件或目录 | `UNIPROTFF_CCD` |

配置写在工作区的 `uniprotff-config.json`，文件位置可用 `config show` 查看。优先级依次为显式命令参数、环境变量、已保存配置、自动发现。工作区内的工具保存为相对路径。配置文件可以随工作区迁移，也可通过 `UNIPROTFF_ROOT` 为不同项目使用各自的配置。ORCA 和 Amber 26 按官方许可取得。

## 首次运行

```bash
uniprotff show structure.cif
uniprotff build structure.cif --ff ff19sb -o runs/my-system
```

可以用真实 PDB/mmCIF 输入，或者使用 `doctor` 显示的 `Examples` 目录中的 `ala-tripeptide.pdb` 做快速检查。`build` 默认用 ff19SB 配 OPC，`--ff charmm36m` 使用 CHARMM36m 配改进 TIP3P。参数目录、模型检查点和示例随 wheel 安装。

需要生产模拟时，先通过 `uniprotff config` 找到 GROMACS 2026.4。

```bash
uniprotff doctor --require gromacs
uniprotff simulate runs/my-system
uniprotff trajectory-qc runs/my-system
```

## 补建蛋白链内缺段

在选好的环境中安装 `gap` 扩展。需要指定 CPU 或 CUDA 版 PyTorch 时，先用该环境安装对应的 PyTorch。

```bash
python -m pip install 'uniprotff[gap]'
uniprotff models esm2 --download
uniprotff doctor --verify --require gap
uniprotff repair-gaps structure.cif -o repaired.cif
```

首次下载 ESM-2 编码器约 31 MB。随后可用本地缓存离线补链。较大的 ESM-C 编码器按需用 `uniprotff models esmc --download` 下载，运行补链时加入 `--esmc`。模型命令默认使用 `https://hf-mirror.com`，按固定版本和 SHA-256 核对编码器文件。安装随附的 `gap-1aki.cif` 含一段用于自检的内部缺段。

## 迁移到另一台机器

1. 在目标机准备 Python 环境，用 wheel 重新安装 UniProtFF。
2. 复制输入、结果、自定义参数、所需模型缓存和 `uniprotff-config.json`。`uniprotff doctor` 的 `Workspace` 显示当前工作区。用 `UNIPROTFF_ROOT` 指定新位置。迁移 GROMACS 构建和生产任务时一并复制含 `exports/` 和 `md/` 的构建目录。
3. 运行 `uniprotff config show` 和 `uniprotff doctor --verify`。如工作区外部工具的绝对路径发生变化，可以用 `config set` 更新。在原参数下再执行 `uniprotff simulate`，程序会验证或恢复检查点。

```bash
export UNIPROTFF_ROOT="$PWD/uniprotff-data"
uniprotff config
uniprotff doctor --verify --require gromacs
```

如需切换统一参数目录索引，可设置 `UNIPROTFF_PARAMETER_CATALOG`。

## 离线安装

使用与项目版本、目标 Python 和操作系统匹配的离线依赖包。F25 验证的依赖集适用于 Linux x86_64、glibc 2.34 或更新版与 CPython 3.14，包含 CPU 版 PyTorch。解包后在其目录中运行。

```bash
python -m pip install --no-index --find-links wheels --require-hashes -r requirements.txt
uniprotff doctor --verify
```

预训练编码器可从已有工作区复制，或在联网时预下载。源码用户可在与目标一致的环境中通过 `python -m pip wheel -i https://pypi.tuna.tsinghua.edu.cn/simple/ --wheel-dir wheels .` 准备基本依赖；补链功能使用 `'.[gap]'`。
