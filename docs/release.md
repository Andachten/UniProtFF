# PyPI 发布

在项目环境中构建源码发行包和 wheel，并核对发行元数据。

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ build twine
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple/ python -m build --outdir dist/pypi/0.3.1
python -m twine check --strict dist/pypi/0.3.1/*.whl dist/pypi/0.3.1/*.tar.gz
```

Python 发布包包含源码、参数目录、示例和自训补链检查点。源码发行包还包含测试夹具和补链训练脚本。GROMACS、Amber、AmberTools、ORCA、预训练编码器和开发环境从各自的安装来源取得。公开分发前由维护者确认代码和随包数据、检查点的分发许可，并记录对应的许可证及必要的署名。

## 发布核对

从干净的 UniProtFF 源码检出构建。先在新环境安装 wheel，并运行 `uniprotff doctor --verify`、源码所附测试和一个最小结构构建，再核对 PyPI 是否已有同一版本。配置包维护者的 PyPI 凭据后，可用 Twine 上传经验证的发行文件。已有版本使用新的版本号发行后续变更。

成功发布后可以直接安装。

```bash
python -m pip install uniprotff
uniprotff config
uniprotff doctor --verify
```
