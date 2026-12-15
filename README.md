# Mutual information and ergotropy loss at the first boundary crossing

[中文说明](README_CN.md) · [Citation](CITATION.cff) · [File checksums](SHA256SUMS.txt)

How much single-copy work becomes inaccessible when a phase tag crosses the edge of a controlled region? In this number-conserving circuit, the exterior site stays thermal and the probability distribution of the regional energy is unchanged at that step. The classification is for first crossings, not a claim of permanent irreversibility.

## Selected materials

- [English manuscript · 英文研究稿](first-crossing/First-crossing-ergotropy-and-mutual-information.pdf) · [LaTeX](first-crossing/main.tex)
- [Proof guide · 中文证明导读](first-crossing/第十轮研究-首次跨界双侧界的参数分类与证明导读.pdf)
- [Fixed-parameter example · 零净能流与精确功损](fixed-parameters/README.md)
- [General criterion and counterexamples · 一般判据与反例](general-criterion/README.md)

These are separate projects with independent reproduction scripts. Start with `first-crossing/`. Earlier reports document the development of the model; for the classification use the English manuscript.

## Run

Use a fresh Python environment and a disposable working copy: scripts may regenerate output files. Commands start at the repository root.

```sh
cd first-crossing
python3 -m pip install -r requirements.txt
bash reproduce.sh audit
```

## Research record

Research snapshot, not a peer-reviewed publication. Methods, code and writing were prepared with AI assistance. Cite `concorde-blade`, this repository and the exact commit used. No priority claim is implied. The checksums identify the archived inputs and results, not a guarantee of scientific correctness.
