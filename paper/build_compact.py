"""从共用模型、结果、参考文献生成四页正文。附录 A 至 C 由完整版统一收录。"""
from pathlib import Path

p = Path(__file__).resolve().parent
src = (p/"problem1.tex").read_text(encoding="utf8")
header = src[:src.index(r"\subsection{研究问题")]
intro = (p/"compact_intro.tex").read_text(encoding="utf8").strip()
tail = src[src.index(r"\subsection{初始排序模型与比较设计"):src.index(r"\input{problem1_appendix.tex}")]
tail = tail.replace("筛选与同分规则见附录 B。", "附录 A 至 C 见完整版。")
(p/"problem1_compact.tex").write_text(header+intro+"\n"+tail+"\\end{document}\n",encoding="utf8")
