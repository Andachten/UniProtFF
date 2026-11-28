# GFP 成熟发色团

## 1EMA 结构

1EMA 是 1.90 Å 分辨率的 *Aequorea victoria* GFP S65T 晶体结构。成熟发色团由 Thr65、Tyr66 和 Gly67 形成，在链 A 登记为 `CRO 66`。咪唑啉酮环通过环外双键与酚环形成共轭系统。 [RCSB PDB 1EMA](https://www.rcsb.org/structure/1EMA) · [wwPDB CCD CRO](https://www.rcsb.org/ligand/CRO)

| 1EMA 的共价连接 | 晶体距离 |
| --- | ---: |
| Phe A:64 `C` — CRO A:66 `N1` | 1.3319 Å |
| CRO A:66 `C3` — Val A:68 `N` | 1.3321 Å |

`show` 和 `analyze` 的 `chromophores` 条目记录识别出的组分、前体、结构连接来源、原子名称、距离和连接置信度。缺少某端的连键信息时记录预期连接原子。晶体重原子坐标保留质子化的不确定性。

## 查看结构

F25 案例目录 `runs/special-extra-10ns/chromophore/` 中含 `source/1EMA.cif`、`source/1EMA.pdb`、`source/ccd/CRO.cif`、`gfp-chromophore.png` 及 `gfp-chromophore.html`。左图显示完整蛋白的 Cα 轨迹与 β 链，绿线标记 CRO。右图放大发色团共轭环、酚氧及两端的肽键。图中的键按 CCD 或晶体连接绘制，着色用于辨认结构。

```bash
case_dir=runs/special-extra-10ns/chromophore
./.venv/bin/python -m uniprotff show "$case_dir/source/1EMA.cif" --site A:66
./.venv/bin/python -m uniprotff show "$case_dir/source/1EMA.cif" --site A:66 \
  --ccd "$case_dir/source/ccd" --view "$case_dir/gfp-chromophore.png"
./.venv/bin/python -m uniprotff show "$case_dir/source/1EMA.cif" --site A:66 \
  --view "$case_dir/gfp-chromophore.html"
```

PNG 使用项目内的 Matplotlib 3.11.2，可离线打开。可旋转的 HTML 使用 py3Dmol 3.0.0，浏览器打开时从其固定版本 CDN 载入 3Dmol.js。项目默认 CCD 缓存位于 `downloads/ccd/`，其他 CCD 可通过 `--ccd` 指定。

## 局部 MD 模型

两个模拟体系都从同一组晶体重原子出发，保留 `Phe64–CRO66–Val68`、两条实验肽键和两个侧链，外侧按各家族的原生带电端基补齐为 Phe `NH₃⁺` 和 Val `COO⁻`。`source/local-heavy-atom-map.json` 保存 40 个重原子，其中 22 个来自 CRO。两种质子化状态使用各自原生基态参数，轨迹同时反映质子化和力场的差异。完整 GFP 展示使用原始 1EMA 结构，溶液模拟使用上述局部片段。

| 目录 | CRO 状态 | 原生参数 | 体系原子 |
| --- | --- | --- | ---: |
| `ff19sb_opc` | 酚盐，−1e | AmberTools 26 `leaprc.xFPchromophores`、ff19SB、OPC 与配套离子 | 2080 |
| `charmm36m_tip3p` | 中性酚，0e | CHARMM Feb2026 蛋白与 CGenFF 5.0、`toppar_all36_prot_modify_res.str` 的 CRO、改良 TIP3P 与配套离子 | 2681 |

Amber 起始体系保留 500 个 OPC 水和 3 个 Na⁺、2 个 Cl⁻。原生 O–M 平衡距离 0.15939833 Å，500 个虚拟点的原生权重均在导出前逐一核对。CHARMM 起始体系保留 867 个三位点水和各 2 个 Na⁺、Cl⁻，氢位点带原生非零 Lennard–Jones 参数。CHARMM 从 RTF 明确应用有序 improper 四元组，并记录在 `charmm36m_tip3p/native/explicit-impropers.json` 中。两套包含溶剂和离子的体系总电荷均为 0e，见各自 `preparation-report.json` 的输入来源和 SHA-256。 [Amber GFP 参数论文](https://doi.org/10.1021/acs.jpcb.3c01486) · [MacKerell 实验室 CHARMM 发行页](https://mackerell.umaryland.edu/charmm_ff.shtml)

每套模型均通过实际 OpenMM 最小化和 500 步 NVT 质检，以及 GROMACS 2026.4 的 `grompp -maxwarn 0` 和 25 步试跑。各家族的 `exports/` 含 `system.top`、`system.itp`、`system.gro`、OpenMM 系统和坐标。`qc/qc-report.json` 与 `gromacs-preflight/preflight-report.json` 分别给出检验门限和实跑结果。`prepare.py` 和 `gromacs_preflight.sh` 保存生成流程。
