# 参数目录与 PDB 元素覆盖

在项目根目录使用已经安装到 .venv 的 CLI。

    ./.venv/bin/uniprotff params
    ./.venv/bin/uniprotff params ethanol --ff ff19sb --verify
    ./.venv/bin/uniprotff build tests/data/chemistry_ala_ethanol.pdb --preset ethanol --ff ff19sb
    ./.venv/bin/uniprotff elements Pt
    ./.venv/bin/uniprotff elements --verify --json

## 参数目录

parameters/catalog.json 保存每个参数 ID 在每个力场家族的当前版本。parameters/data 保存具体文件及验收证据。条目带有电荷与化学态、适用范围、父力场、水模型、来源和每个文件的 SHA-256。将版本更新与参数、来源及验收记录一起登记。params --verify 可核对本地文件以及声明的累计生产时长。

- component 适用于相同化学结构、质子化态和命名的组分。build --preset 在用户输入结构时选择相同力场家族的模板。
- site 要求结构文件的 SHA-256 和模型号相符。此类条目可包含有明确原子映射的配位或共价参数。
- reference 保存原始厂商或论文参数、适用条件和验证证据。params ID 的详细输出提供实际文件路径。

移植模板时需要区分构型、质子化、氧化态、配位类型和水模型。已发表参数与目标化学态及父力场一致时可直接复用。对位点特异的配位和成键，可用对应 ORCA 参考校验或拟合。比较参数时，构象、相互作用能和实验观测分别提供约束。10 ns 作业验证体系的可运行性和结构在该窗口内的行为。

## PDB 元素

parameters/pdb-elements.json 包含全部 118 种元素的 CCD 检索结果、已发布组件和沉积坐标示例。用于确认元素出现的坐标原子占有率须大于零。D 归入 H，CCD 同位素记录单独保存。

parameters/element-validation.json 根据生产运行的拓扑、输入校验值与检查点报告生成。elements 把沉积坐标、参数条目和已有 10 ns 的体系并列显示。出现在一套已验收拓扑中代表该化学态和环境有一条实跑证据。

parameters/native-ion-audit.json 保存已安装的单原子模板与其水模型的单点能量和力核验，便于查询适用离子价态及 Lennard-Jones 系数。

## ORCA 重元素

prepare 默认识别 def2 基组给 Rb 至 Rn 元素使用的标量相对论 def2-ECP。X2C、DKH、ZORA 可通过 --relativity 选择，并使用与哈密顿量匹配的重收缩基组。DKH 或 ZORA 下可用 --basis-on 设置较重元素的 SARC 基组，量化清单保存最终选择。

    ./.venv/bin/uniprotff prepare ferrocene.xyz --job-dir runs/qm-ferrocene \
      --charge 0 --multiplicity 1 --method PBE0 --basis x2c-SVPall --relativity x2c

完整 QM 工作流可通过 ORCA 原生 GFN2-xTB 做构象预优化。启用标量相对论时，默认 ESP 延用参考优化的哈密顿量和轨道基组。

电子态由结构、化学组成和已发表证据确定。电荷、自旋多重度、金属氧化态、赝势替代的核心电子数及输出应随参数一起登记。固定拓扑的经典模型适用于所登记的电子态。涉及显著自旋–轨道耦合的目标性质需要相应的电子结构比较。

[wwPDB 化学组分字典](https://www.wwpdb.org/data/ccd) · [RCSB 搜索接口](https://search.rcsb.org/) · [ORCA 相对论模型](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/relativistic.html) · [ORCA 基组表](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html)
