# 蛋白链内缺段修补

在 F25 项目根目录运行。输入使用含沉积序列映射的 mmCIF，也接受压缩的 mmCIF。默认先用冻结的 ESM-2 8M 序列编码器。复合物候选全部被几何筛掉时，默认命令会尝试已安装的 ESM-C 300M 检查点。可用 `--esmc` 直接指定 ESM-C。

~~~bash
./.venv/bin/uniprotff repair-gaps input.cif -o repaired.cif
./.venv/bin/uniprotff repair-gaps complex.cif --esmc -o repaired-complex.cif
./.venv/bin/uniprotff build repaired.cif --repair --ff ff19sb -o runs/repaired
./.venv/bin/uniprotff simulate runs/repaired --ns 10 --gpu 0
~~~

默认在项目根目录查找 `.local/gap-flow/esm2-8m`。用 `--checkpoint DIR` 指定其他训练结果，用 `--chain A` 选链，用 `--model 2` 选沉积的第二个模型。F25 的本地权重在 `downloads/gap-flow/`。如移动权重目录，用 `--encoder DIR` 指定新位置。程序校验编码器和流模型的权重哈希。

## 结构处理

- 程序使用 `_pdbx_poly_seq_scheme` 及未观测残基记录恢复作者编号和插入码。当前检查点覆盖 1–12 个连续的标准氨基酸，左右各需有完整的实验主链。一处缺段涉及未解析的共价键或金属配位端点、未知序列、编号冲突或超出模型长度时，会列入报告。零占有率坐标不参加锚点选择和冲突检查。内部缺段中已有零占有率或无有效坐标的原子记录时，程序保留这些记录并报告该区间待处理，以避免生成重复的原子身份。
- 生成模型在固定两侧实验锚点的局部参考系中采样缺段的 N、Cα、C 和 O。附近同链和邻链的实验 Cα 提供空间条件。所有现有链、配体及其他非水重原子参与冲突检查。
- PDBFixer 提供新残基的标准侧链，OpenMM 在固定实验锚点和周围原子的情况下松弛新坐标。候选须通过两端闭合、反式肽键、标准氨基酸手性及重原子碰撞检查。后续母力场构建仍由 `build` 选择，ff19SB 使用 OPC，CHARMM36m 使用改进 TIP3P。
- 程序以原始 mmCIF 为底稿，只插入所接受缺段的重原子，并对现有的每条 `_atom_site` 记录逐字段核验。原始原子 ID、坐标、占有率、实验 B 因子、替代构象和其他沉积模型随原始记录保留。新原子的 B 因子为未知，沉积的未观测记录保留其原始实验含义。
- `repaired.gap-repair.json` 保存源文件和权重的校验值、原子映射、候选几何检查和未解决原因。存在未解决的内部缺段或整条未观测链时，命令返回 2，并保留可查看的结果文件。整条未观测链在报告中单独登记。末端缺失在报告中标记为 `terminus`。

## 训练与对照

训练以人工遮挡实验结构为主。对具有连续实验肽键和完整主链的片段按长度抽样，输入为去掉该段坐标的结构、同一条已知序列和固定邻链。遮挡前的实验坐标提供 flow matching 目标。先划分结构再生成遮挡，可在不同长度和构象上复用同一个实验条目。下载清单、拆分、权重哈希及 held-out 指标保存在 `training.json`。

F25 首轮使用 441 条选定实验链，其中训练、验证和测试分别为 332、55 和 54 条链。每个编码器训练 3000 步，每次训练使用 31,872 个可采样的遮挡位置。在 F25 已缓存条目的测量中，载入实验数据用时 5.68 秒，枚举遮挡用时 1.31 秒。下表为独立遮挡的流模型原始候选 Cα RMSD 中位数，计算在实验坐标系内，发生在闭合和侧链装配之前。

| 测试集 | 遮挡数 | 直线插值 | ESM-2 8M | ESM-C 300M |
| --- | ---: | ---: | ---: | ---: |
| 1–4 个残基 | 62 | 2.88 Å | 2.57 Å | 2.58 Å |
| 5–8 个残基 | 69 | 4.00 Å | 3.70 Å | 3.63 Å |
| 9–12 个残基 | 61 | 5.90 Å | 5.00 Å | 4.53 Å |
| 选入邻链空间条件 | 33 | 3.74 Å | 3.59 Å | 3.68 Å |
| 全部 | 192 | 3.74 Å | 3.56 Å | 3.48 Å |

可选的 AF2 教师面向训练集中真正没有实验坐标的区间。先按沉积序列核对 AF2 结果，再按两侧锚点拟合预测坐标。只有达到缺段 pLDDT 均值 85、所有缺段及直接锚点残基 pLDDT 80、两端锚点几何要求和肽链连续性的预测才进入训练。伪标签以 0.30 倍损失权重混入实验遮挡批次。F25 离线单序列试验运行了 20 条 AF2 预测，25 个局部候选全部因置信度不足被筛除。上述检查点均来自实验遮挡。 [AlphaFold 2](https://github.com/google-deepmind/alphafold) · [Flow Matching](https://arxiv.org/abs/2210.02747)

~~~bash
./.venv/bin/python scripts/fetch_gap_corpus.py downloads/gap-flow/rcsb --limit 520
./.venv/bin/python scripts/train_gap_flow.py downloads/gap-flow/rcsb \
  --encoder downloads/gap-flow/esm2-8m -o .local/gap-flow/esm2-8m
./.venv/bin/python scripts/train_gap_flow.py downloads/gap-flow/rcsb \
  --encoder downloads/gap-flow/esmc-300m --encoder-family esmc -o .local/gap-flow/esmc-300m
~~~

项目内的训练和推理依赖可用以下命令安装。

~~~bash
./.venv/bin/python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ -e '.[gap]'
~~~

使用 F25 已安装的 CUDA Torch 时，在当前命令设置 `PYTHONPATH="$PWD/.local/gap-torch-cu128"` 并选择空闲 GPU。训练流程进程独立运行，实验数据、下载权重和生成检查点均留在项目目录。

### 本地 AF2 教师复现

~~~bash
./.venv/bin/python scripts/prepare_gap_teacher.py downloads/gap-flow/rcsb .cache/gap-flow/af2-teacher --limit 20
CUDA_VISIBLE_DEVICES=2 XDG_CACHE_HOME="$PWD/.cache/gap-flow/af2-runtime" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false /home/b208/miniconda3/envs/alphafold2/bin/colabfold_batch \
  .cache/gap-flow/af2-teacher/queries.fasta .cache/gap-flow/af2-teacher/predictions \
  --data /home/b208/.cache/colabfold --msa-mode single_sequence --model-type alphafold2_ptm \
  --num-models 1 --num-recycle 3 --random-seed 4182
./.venv/bin/python scripts/prepare_gap_teacher.py downloads/gap-flow/rcsb .cache/gap-flow/af2-teacher \
  --predictions .cache/gap-flow/af2-teacher/predictions
~~~

通过审核的片段可作为 `train_gap_flow.py --teacher .cache/gap-flow/af2-teacher/teacher.json` 的输入。用同一初始权重、随机种子和步数分别续训，可以在实验测试集上量化教师的作用。

## 外部实验遮挡

| 原始实验结构 | 区间 | 编码器 | 通过几何筛选的 Cα RMSD | 缺段外保留原子记录 | 最大实验坐标位移 |
| --- | --- | --- | ---: | ---: | ---: |
| 1AKI 单体溶菌酶 | A 65–74 | ESM-2 | 5.40 Å | 1005 | 0 Å |
| 1AAR 双泛素界面 | A 5–12 | ESM-2 | 5.61 Å | 1160 | 0 Å |
| 1AAR 双泛素界面 | A 5–12 | ESM-C | 4.82 Å | 1160 | 0 Å |

RMSD 为最终写出的候选对被遮挡实验坐标的误差，使用同一个实验参考系。生产输入使用每个缺段 56 个候选的修补结果。1AAR 中沉积的 A76 Gly–B48 Lys 异肽键保留。几何验收、生产轨迹和遮挡准确度各有报告。早期试跑用了符号错误的 Cα 手性判断。正式输入以三份沉积结构和已知 L/D Ala 夹具校准，运行目录带有 `l-stereo-`。证据目录为 `runs/gap-flow-validation/`。

### 分层评估

用未参与训练的实验结构生成遮挡输入。记录补建结果和同一实验参考系中的直线插值对照，再汇总实际接受率与误差。若修补报告与坐标 SHA-256 匹配，评分也记录候选筛选数量与实际使用的编码器。

~~~bash
./.venv/bin/python scripts/benchmark_gap_flow.py mask original.cif --chain A --first 65 --last 74 -o masked.cif
./.venv/bin/uniprotff repair-gaps masked.cif -o repaired.cif
./.venv/bin/python scripts/benchmark_gap_flow.py score original.cif --repaired repaired.cif \
  --chain A --first 65 --last 74 -o scored.json
./.venv/bin/python scripts/benchmark_gap_flow.py summarize scored.json other-score.json -o benchmark.json
~~~

汇总按长度、邻链环境、锚点占有率和编码器分别登记样本数、覆盖率及已解决位点的 Cα RMSD。界面按实验缺段与其他链 Cα 的 8 Å 接触定义，单案例记录建模接触的精确率和召回率。锚点质量字段记录两侧主链原子记录的最小正占有率。超出检查点范围或几何筛选失败的案例也可评分，并计入覆盖率的分母。RMSD 只在有遮挡前实验坐标的案例上计算。汇总时可用 `--production-index` 关联已有的生产验收索引。只有补建结构和实验参考的校验值都匹配时，才会附上对应的物理验收和轨迹证据。

## 真实沉积缺段

独立测试分区的 1TFF（Otubain-2）存档在 A198–204 有七个未观测残基。补入的 53 个重原子通过闭合、立体中心和重原子冲突检查。1,926 个原有原子记录逐字段一致。同链 N 端六个未观测残基按原始范围保留。 [RCSB 1TFF](https://www.rcsb.org/structure/1TFF)

## 10 ns 生产验收

五条 GROMACS 2026.4 生产均达到 10 ns，每条保留 1,001 帧并通过自动质检。末帧及检查点均为 10,000 ps，XTC 和 CPT 的 SHA-256 已复核。
新增手性中心的方向来自原始实验结构。逐帧按周期盒最小镜像求键向量，未观测到翻转。

| 缺段 | 编码器 | 母力场与水模型 | 生产时长 | 核验的新增手性中心 |
| --- | --- | --- | ---: | ---: |
| 1AKI A65–74 | ESM-2 | ff19SB／OPC | 10 ns | 9 |
| 1AKI A65–74 | ESM-2 | CHARMM36m／改进 TIP3P | 10 ns | 9 |
| 1AAR A5–12 | ESM-2 | ff19SB／OPC | 10 ns | 10 |
| 1AAR A5–12 | ESM-C | ff19SB／OPC | 10 ns | 10 |
| 1TFF A198–204 | ESM-2 | ff19SB／OPC | 10 ns | 8 |

1AAR 的生产输入保留沉积 Gly–Lys 异肽键重原子，为酰胺补氢后重新用 OPC 溶剂化，并按该位点原子身份映射已验证的 ff19SB 模板及 C–N 伸缩项。
运行工作区的生产索引记录各体系的水模型、校验值、全帧手性检查和原始参照。运行 `trajectory-qc` 可为自己的体系生成对应验收报告。
