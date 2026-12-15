# 开放量子系统中的环境关联与局域可提取功

[English](README.md) · [引用信息](CITATION.cff)

在守数比特电路中研究关联首次跨出控制区时的局域功损。区外站保持热态，区内总能量分布不变。主稿给出互信息与单副本功损可定量比较的条件和反例；附录项目分别提供定参实例和更一般的守能判据。不是固定区域的长期不可逆性或计入控制成本后的净功。

## 阅读与复算

- [English manuscript · 英文研究稿](first-crossing/First-crossing-ergotropy-and-mutual-information.pdf) · [LaTeX](first-crossing/main.tex)
- [Proof guide · 中文证明导读](first-crossing/第十轮研究-首次跨界双侧界的参数分类与证明导读.pdf)
- [Fixed-parameter example · 零净能流与精确功损](fixed-parameters/README.md)
- [General criterion and counterexamples · 一般判据与反例](general-criterion/README.md)

These are separate projects with independent reproduction scripts. Start with `first-crossing/`. Earlier reports document the development of the model; for the classification use the English manuscript.

请在独立的 Python 环境、仓库副本的根目录中运行；部分脚本会覆盖生成数据。

```sh
cd first-crossing
python3 -m pip install -r requirements.txt
bash reproduce.sh audit
```

本仓库是 AI 辅助研究的阶段性记录，未经同行评议，不主张已确认首创。引用时请注明 `concorde-blade`、仓库名与所用提交的完整哈希。
