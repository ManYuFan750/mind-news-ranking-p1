"""One-page supplement using the archived predictions, paired intervals and curves."""
from pathlib import Path
from io import BytesIO
import csv
import json

import pymupdf as fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "output" / "pdf"
INK, GREY, RED, RULE = "#1D2023", "#515860", "#841731", "#C8CBCE"
W,H=A4
L,R=48,W-48


def read(name):
    with (BASE/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build():
    scores = {r["model"]:r for r in read("scores.csv")}
    pairs = {r["comparison"]:r for r in read("paired.csv") if r["metric"]=="ndcg5"}
    epochs = {}
    for mode in ("title","abstract","semantic"):
        runs = [json.loads((BASE/"runs"/mode/str(s)/"progress.json").read_text("utf8"))
                for s in range(20261217,20261220)]
        epochs[mode] = " / ".join(str(r["selected_epoch"]) for r in runs)
    for k,f in {"song":"simsun.ttc","hei":"msyhbd.ttc","sans":"msyh.ttc",
                "num":"times.ttf","bold":"timesbd.ttf"}.items():
        pdfmetrics.registerFont(TTFont(k, "C:/Windows/Fonts/"+f))
    data=BytesIO()
    c=Canvas(data,pagesize=A4)
    c.setTitle("NRMS 的训练轮数与新闻表示")
    c.setAuthor("高维数据分析")

    def text(x,y,s,font="sans",size=10,color=INK,align="left",maxwidth=None):
        w=pdfmetrics.stringWidth(s,font,size)
        if maxwidth is not None and w>maxwidth+.5:
            raise ValueError((s,w,maxwidth))
        c.setFont(font,size)
        c.setFillColor(HexColor(color))
        {"left":c.drawString,"right":c.drawRightString,"center":c.drawCentredString}[align](x,H-y,s)

    def rule(y,color=RULE,width=.5):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.line(L,H-y,R,H-y)

    def heading(y,n,s):
        text(L,y,n,"bold",13,RED)
        text(L+21,y,s,"hei",11)

    def row(y,strings,loc,header=False):
        for i,(s,(x,align,m)) in enumerate(zip(strings,loc)):
            font = "hei" if header else ("sans" if i==0 or "—" in s else "num")
            text(x,y,s,font,9 if header else (9.45 if font=="sans" else 10.9),
                 GREY if header else INK,align,m)

    text(L,37,"高维数据分析   /   Problem 1 补充实验","hei",9,RED)
    text(R,37,"MIND-small    ·    2019 年 11 月","sans",8.8,GREY,"right")
    rule(46,RED,1.1)
    text(L,75,"NRMS 的训练轮数与新闻表示","hei",19)
    text(L,96,"选轮对标题版的平均排序表现影响较小。采用课程语义向量并保留用户层注意力后，三个随机种子",
         "song",10.7,INK,"left",R-L)
    text(L,112,"的开发得分均超过余弦基线。下表将固定轮次与逐个种子选轮的结果分列。","song",10.7)
    heading(138,"01","11 月 13 日的完整列表排序表现")
    loc = [(L+3,"left",133),(227,"center",80),(339,"right",73),
           (415,"right",72),(478,"right",57),(R-4,"right",62)]
    rule(147,INK,.85)
    row(161,["方法","所选轮次","固定三轮","选轮后","种子间 SD","AUC"],loc,True)
    rule(167,INK,.45)
    for y,(m,title) in zip([181,197,213,229],[("title","NRMS 仅标题"),
                    ("abstract","NRMS 标题与摘要均值"),("semantic","课程向量与用户注意力"),
                    ("cosine","课程向量余弦基线")]):
        v=scores[m+"_best" if m!="cosine" else m]
        vals = [title,epochs.get(m,"—"),("%.5f"%float(scores[m+"_e3"]["ndcg5"])) if m!="cosine" else "—",
                "%.5f"%float(v["ndcg5"]),"%.5f"%float(v["ndcg5_seed_sd"]) if m!="cosine" else "—",
                "%.5f"%float(v["auc"])]
        row(y,vals,loc)
    rule(236,INK,.85)
    text(L,250,"注　固定三轮与选轮后两列均为 nDCG@5。SD 为选轮后 nDCG@5 在三个种子间的样本标准差。AUC 使用所选轮。",
         "sans",8.1,GREY,"left",R-L)
    text(L,263,"各列按 6,327 次展示等权计算。余弦基线无需选轮。轮次依次对应种子 20261217、20261218、20261219。",
         "sans",8.1,GREY,"left",R-L)
    heading(288,"02","训练损失与验证集表现")
    # Insert the vector Matplotlib page at its native aspect ratio.
    fig_rect=fitz.Rect(L-1,296,R+1,296+(R-L+2)*.55)
    heading(588,"03","同一批读者上的 nDCG@5 配对差值")
    loc2=[(L+3,"left",235),(375,"right",85),(R-4,"right",145)]
    rule(597,INK,.85)
    row(611,["比较（前者减后者）","平均差值","95% 区间"],loc2,True)
    rule(617,INK,.45)
    for y,(key,title) in zip([631,647,663,679],[
        ("title_best - title_e3","标题版选轮后与固定三轮"),
        ("abstract_e3 - title_e3","加入摘要与仅标题（均固定三轮）"),
        ("abstract_best - title_best","加入摘要与仅标题（各自选轮）"),
        ("semantic_best - cosine","课程向量与用户注意力相对余弦基线")]):
        p=pairs[key]
        val=lambda field: ("%+.5f"%float(p[field])).replace("-","−")
        row(y,[title,val("difference"),"[ "+val("lower")+",  "+val("upper")+" ]"],loc2)
    rule(686,INK,.85)
    text(L,701,"各次展示先计算同种子配对差值，再对三个种子取平均。按 4,220 位读者配对重抽 2,000 次，区间反映读者抽样波动。",
         "sans",8.1,GREY,"left",R-L)
    for i,line in enumerate([
        "标题版使用 GloVe 和两层多头自注意力。摘要版将摘要词向量均值作为额外输入，保留完整标题。",
        "课程向量版将 384 维标题与摘要向量投影到 256 维，保留用户层注意力，同时改变了新闻表示与编码结构。",
        "各模型在 12 日逐轮验证，最多训练 20 轮，连续 4 轮无提升时停止。按所选轮次用 9 至 12 日数据重新拟合。",
        "13 日用于开发比较，14 日及 E1、E2 继续留出。"
    ]):
        text(L,726+16*i,line,"song",9.75,INK,"left",R-L)
    rule(791)
    text(L,806,"数据来源　MIND-small、课程样本划分及新闻语义向量","sans",8.3,GREY)
    text(R,806,"NRMS    /    1","hei",8.4,RED,"right")
    c.save()
    OUT.mkdir(parents=True,exist_ok=True)
    with fitz.open(stream=data.getvalue(),filetype="pdf") as d,fitz.open(BASE/"learning_curves.pdf") as chart:
        d[0].show_pdf_page(fig_rect, chart, 0)
        d.save(OUT/"NRMS_supplement.pdf",deflate=True,garbage=4)


if __name__=="__main__":
    build()
