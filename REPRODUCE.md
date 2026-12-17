# 复现 Problem 1

## 阅读和重绘

报告位于 [paper/output/pdf](paper/output/pdf)。两版的第 1.5 节都概述了 NRMS 补充实验。完整版附录 C 保留单次训练的基准，附录 D 报告三种输入、三个种子的逐轮表现与配对比较。详见 [补充实验说明](paper/nrms_study/README.md)。

在仓库根目录打开 PowerShell。以下命令使用仓库内的日志和汇总表，生成表 D1、表 D2、图 D1 和独立的单页摘要。字体路径按 Windows 设置。仅生成两张表时，tables.py 只需 Python 标准库。

~~~powershell
python -m pip install -r requirements.txt
Set-Location -LiteralPath paper
python -B -X utf8 nrms_study/tables.py
python -B -X utf8 nrms_study/curves.py
python -B -X utf8 nrms_study/report.py
~~~

## 主报告排版

仓库已经包含 LaTeX 表格和插图。在 paper 目录使用 XeLaTeX 编译，原环境为 TeX Live 2026、Windows 宋体与黑体、Times New Roman、Linux Libertine G 和 TeX Gyre Termes Math。绘图另用微软雅黑。两版共用第 1.4、1.5 节、末段研究问题及参考文献。精简版前半部分取自 compact_intro.tex。

~~~powershell
python -B -X utf8 build_compact.py
foreach ($name in @("problem1", "problem1_compact")) {
    foreach ($pass in 1,2) {
        xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=output/pdf "$name.tex"
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX failed" }
    }
}
~~~

## 从原始数据开始

使用 64 位 Python 3.13。首次训练在独立 Python 环境中安装 requirements.txt 以及 CPU 版 PyTorch。安装只需执行一次。

~~~powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
~~~

在仓库根目录或其同一个上级目录准备以下本地文件。MIND 训练包保持原压缩格式，课程划分和嵌入文件保持原名。脚本通过元数据核对哈希。GloVe 也可放在 paper 目录。

~~~text
MINDsmall_train.zip
glove-wiki-gigaword-300.gz
data/
    sample_split.csv
    news_embedding_index.tsv
    news_embedding.npy
    embedding_metadata.json
~~~

[GloVe 6B 300d 压缩文件](https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz) 的 MD5 为 29e9329ac2241937d55b852e8284e89b。MIND-small 原始新闻来自 Microsoft MIND，384 维表示由课程提供，编码器为 sentence-transformers/all-MiniLM-L6-v2。样本以课程划分表中的 train 来源和 development 标记为准。排序实验只使用 2019 年 11 月 9 至 13 日的候选及点击标签。

下列脚本按顺序生成各项中间结果，运行会更新相应的统计文件。若计划保留已有结果，建议使用新的克隆目录。所有命令均从 paper 目录执行。

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "4"
$scripts = @(
    "describe", "history_check", "paired_choice", "figures", "baseline_counts",
    "rank_linear", "rank_evidence", "nrms", "rank_results",
    "check_heat", "screen", "cold_ties", "score_selected", "heat_report",
    "tree_screen", "tree_compare", "tree_boundary", "tree_diagnostics", "tree_report",
    "semantic_results", "build_compact"
)
foreach ($script in $scripts) {
    python -B -X utf8 "$script.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
~~~

补充实验在上述脚本生成原始基线分数后执行。batch.py 运行标题和摘要两种输入的六组训练，课程向量变体另运行三组。仅有完成日志而缺少本地权重或预测时，脚本会重新训练。

~~~powershell
$env:KMP_BLOCKTIME = "0"
$env:OMP_WAIT_POLICY = "PASSIVE"
python -B -X utf8 nrms_study/batch.py
foreach ($seed in 20261217,20261218,20261219) {
    python -B -X utf8 nrms_study/run.py semantic $seed --threads 2
}
python -B -X utf8 nrms_study/check_weights.py
python -B -X utf8 nrms_study/evaluate.py
python -B -X utf8 nrms_study/tables.py
python -B -X utf8 nrms_study/curves.py
python -B -X utf8 nrms_study/report.py
~~~

重算后按上方“主报告排版”的步骤编译两版报告。表 D1 和 D2 由脚本写入，正文与附录中的文字解读需与重算结果逐项核对。

模型选择以验证日的 nDCG@5 为主。对同分项按均匀打破并列的期望计分，各次展示等权。区间按读者配对重抽 2,000 次。固定数据和环境下，标题版种子 20261217 第三轮的 12 日与 13 日 nDCG@5 分别为 0.324761 和 0.314093。硬件、库版本和并行设置变化可能带来数值差异。

## 方法来源

- 新闻推荐数据与神经基准分别参考 [MIND](https://aclanthology.org/2020.acl-main.331/) 和 [NRMS](https://aclanthology.org/D19-1671/)，其余文献见完整报告。
- 训练目标、热度特征和模型比较均由本项目代码在课程指定样本上计算。参考材料启发了部分对照设计。参考包、他人文稿和代码不随本仓库分发。
