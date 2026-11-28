# 结构化学感知与局部量化簇

`analyze_structure` 读取 PDB 和 mmCIF，按输入模型及原子顺序建立索引。报告含常规蛋白、改造氨基酸、常见翻译后修饰组分、配体、水、金属和其他聚合物，以及建议处理的靶点。CCD 的聚合物类别和母体组分可补充 Gemmi 固有的残基识别。对于带替代构象的残基，默认优先选择原子覆盖更多、占有率之和更高的构象，并记录选择。输入的模型和源原子索引均从 1 开始。[Gemmi 结构 API](https://gemmi.readthedocs.io/en/stable/mol.html) · [wwPDB CCD](https://www.wwpdb.org/data/ccd)

程序优先使用 LINK、SSBOND、CONECT 或 `_struct_conn`，并检查相邻肽键、二硫键及可能的跨残基共价连接。几何推断连接附有距离和置信度。多个候选竞争同一原子时可通过索引覆写。处理晶体对称伴侣时，先提供包含相关伴侣坐标的结构。

金属报告包含第一配位层、测得的金属–供体距离、最接近的几何、氧化态及自旋候选。距离阈值是基于已发表分布设置的筛查阈值。金属间自旋耦合和未知氧化态需要结合用户提供的电子态。配位几何与价态的初判及其依据均保存在报告中。[金属配位距离研究](https://journals.iucr.org/d/issues/2024/05/00/gm5103/) · [CheckMyMetal](https://pmc.ncbi.nlm.nih.gov/articles/PMC4410975/)

## 化学模板与离线缓存

标准残基模板来自 RDKit。配体和非标准残基可使用结构内附带的化学组分字典、项目 `downloads/ccd/` 的单组分 CIF、`UNIPROTFF_CCD` 指定的路径，或显式 `--ccd` 文件或目录。缓存由 wwPDB CCD 的 RCSB 下载入口提供。目录支持 `CODE.cif` 和以首字符分组的 `c/CODE.cif`。选定组件缺少明确的化学键级时，提供 CCD 或 SMILES 模板。对已有氢原子的分子，RDKit 可按连接关系和给定电荷分配键级。[RDKit 键级 API](https://www.rdkit.org/docs/source/rdkit.Chem.rdDetermineBonds.html) · [RCSB CCD 下载](https://www.rcsb.org/downloads/ligands)

F25 项目缓存含 ALY、CSO、HYP、KCX、MLY、MSE、SEP、TPO、PTR、EOH、GOL、ACT、DMS、ZN、MG、CA、FE、FE2、CU、CU1、MN、CO、NI。可在需要其他组分时从 RCSB 下载其单组分 CIF，或通过 `--ccd` 传入完整的 `components.cif.gz`。

## 簇模型

`build_cluster` 保留核心残基、相连的非肽键组分和金属第一配位层。切断的普通肽键以 ACE、NME 或适合叔胺的二甲基酰胺封端。仅通过侧链相连且能在 CA–CB 单键切断的环境残基可缩为侧链片段，在原键方向补封端氢。以 `compact_environment=False` 保留这些残基的主链。游离肽端根据模板和 pH 补足价态。RDKit 补氢保留被选用的源重原子坐标。电荷初值来自组件定义、基准 pKa 和连接环境，`protonation` 和 `formal_charges` 支持具体覆写。QM 自旋在量化簇层面设置。

```python
from pathlib import Path
from uniprotff.chemistry import analyze_structure
from uniprotff.cluster import build_cluster

source = Path("tests/data/chemistry_mse_tripeptide.pdb")
report = analyze_structure(source)
cluster = build_cluster(source, chain_name="A", seqid="2", ph=7.0)
```

`overrides` 接受以下键。残基使用 `链:残基编号:组分名`，原子使用报告中的一基模型索引。

```json
{
  "protonation": {"A:2:HIS": "HID"},
  "components": {"LIG": {"smiles": "CCO", "atom_mapping": {"C1": 0, "C2": 1, "O1": 2}}},
  "links": [{"atoms": [19, 82], "kind": "coordination", "order": 1}],
  "ignore_links": [[20, 82]],
  "oxidation_states": {"82": 2},
  "formal_charges": {"19": -1}
}
```

SMILES 的 `atom_mapping` 以去氢后保留的 SMILES 原子顺序从 0 编号。电荷或自旋需调整时，传入 `charge` 与 `multiplicity`。生成的形式电荷、QM 总电荷和电子数均可追溯。

## 下游接口

- `atoms[i].qm_index` 从 0 开始，`source.model_atom_index` 从 1 开始。`atoms[i].residue` 使用作者链和残基编号。补充的原子通过 `parent_qm_index` 回溯其重原子。
- `atom_map` 保留双向映射，`cap_groups` 给出封端化学类型、边界原子和成员索引。母力场各自决定参数模板、部分电荷和水模型。结构化学层按普通分子价态识别水。
- `fit_targets` 提供跨原子键、角、旋转键和主链锚点。兼有 φ 和 ψ 的肽残基另提供 CMAP 候选，便于后续按实际母力场检查缺失项。
- `warnings` 提供候选共价连接、价态覆写、重建末端氧和其他假设。算例采用合成短肽、乙醇和简单金属水合簇。
