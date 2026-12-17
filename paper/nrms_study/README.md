# NRMS 补充实验

本目录与原报告的三轮单次训练结果分开保存。实验设置、问题和比较口径见 [plan.md](plan.md)。模型输入和标签全部在本机处理。

## 文件入口

| 文件 | 内容 |
|---|---|
| [补充报告](../output/pdf/NRMS_supplement.pdf) | 一页展示三组对照及其不确定性 |
| [scores.csv](scores.csv) | 13 日各方案在三个种子上的平均表现和种子间样本标准差 |
| [all_runs.csv](all_runs.csv) | 12 日验证和 13 日开发比较的每个种子、输入、轮次、四项指标 |
| [paired.csv](paired.csv) | 同一展示上的配对差值、各个种子的差值及按读者重抽的区间 |
| [learning_curves.png](learning_curves.png) | 12 日选轮时的逐轮得分，以及对应的训练损失 |
| [runs](runs) | 三个输入版本按随机种子分别保存的日志、模型参数和预测 |

title 表示原始标题版，abstract 在完整标题后附加固定的摘要 GloVe 均值。semantic 使用课程 MiniLM 新闻向量和共享线性投影，沿用用户层的 NRMS 注意力结构。e3 表示固定三轮，best 表示在 12 日独立选出的轮次。表内每个分数先对展示取平均，再对模型随机种子取平均。每个摘要输入的 300 维向量固定，标题词向量照常训练。摘要向量按新闻编号排序存放在词嵌入矩阵的附加行，梯度在更新前过滤，每轮后检验这些行逐项不变。

每个运行目录的 progress.json 保存训练损失、耗时和选轮依据。validation.pt 保存在 9 至 11 日训练并由 12 日选出的参数。refit.pt 按相同种子从头训练，使用 9 至 12 日的数据及已选轮数。以 validation 和 refit 开头的 NPZ 文件分别保存 12 日和 13 日的完整候选分数，后缀 e3 和 best 区别固定第三轮与验证所选轮。只有早停选中的权重保存为 PT。若最佳轮早于第三轮，继续训练到第三轮仅用于固定轮次对照。

## 在原项目中复算

在 paper 目录打开 PowerShell。仓库中已保存汇总结果和逐轮日志，可直接用 curves.py 和 report.py 重绘曲线与单页报告。evaluate.py 需要每次运行的 NPZ 预测以及原始实验的 linear_12.npz、linear_13.npz、nrms_12.npz、nrms_13.npz。Git 版本不含逐条分数，从头复算时先按仓库首页的说明重训。若使用本机含 NPZ 的复核压缩包，可直接执行以下命令。

    python -B -X utf8 nrms_study/evaluate.py
    python -B -X utf8 nrms_study/curves.py
    python -B -X utf8 nrms_study/report.py

生成单页报告另用 ReportLab、PyMuPDF 及 Windows 字体。报告中的结果表取自本次复算，换用其他数据或训练配置后需核对文字解读。压缩包保存逐候选预测和脚本，便于直接复核指标。权重与原始数据在本机单独保存，未重复打包。

检查模型参数需要 PyTorch 2.6.0 CPU 和原始输入。check_weights.py 重新生成所有验证与开发候选的预测，对照已保存的分数。可用 --mode 选一个输入版本，--seed 选一个种子，--refit-only 只核对 13 日。

    python -B -X utf8 nrms_study/check_weights.py

## 重新拟合

使用 Python 3.13，CPU 版 PyTorch 可放在仓库根目录的 .nrms_cpu 中，也可装在虚拟环境中。训练程序仅跳过日志标记完成且权重、预测均齐全的运行。完整重训时，建议将本目录下的 Python 脚本复制到 paper 下另一个新目录，以下命令相应替换目录名，以保留原有日志。无需复制 runs 子目录。缓存的摘要均值可由原始文本与 GloVe 重新生成。

    $env:OPENBLAS_NUM_THREADS = "1"
    $env:OMP_WAIT_POLICY = "PASSIVE"
    $env:KMP_BLOCKTIME = "0"
    python -B -X utf8 nrms_study/batch.py
    foreach ($seed in 20261217, 20261218, 20261219) {
        python -B -X utf8 nrms_study/run.py semantic $seed --threads 2
    }

batch.py 最多同时运行三个 CPU 训练任务。只跑一次标题版可执行下行命令。第一次使用摘要时将自动生成按输入内容校验的均值缓存。

    python -B -X utf8 nrms_study/run.py title 20261217 --threads 4
