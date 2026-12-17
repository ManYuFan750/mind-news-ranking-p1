"""Plot each seed up to its own stopping time. No extrapolation or averaging."""
from pathlib import Path
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np

BASE = Path(__file__).resolve().parent


def font(n, bold=False):
    return FontProperties(fname="C:/Windows/Fonts/"+("msyhbd.ttc" if bold else "msyh.ttc"), size=n)


def chart():
    plt.rcParams.update({"pdf.fonttype":42, "font.size":9, "axes.linewidth":.85,
                         "text.color":"#262626", "axes.edgecolor":"#262626"})
    colors = ["#961535", "#c38403", "#344e63"]
    markers = ["o","s","^"]
    folds = [("title","仅标题"), ("abstract","标题与摘要均值"), ("semantic","课程向量与用户注意力")]
    seeds = [20261217,20261218,20261219]
    logs = {(m,s): json.loads((BASE/"runs"/m/str(s)/"progress.json").read_text("utf8"))
            for m,_ in folds for s in seeds}
    with (BASE.parent/"rank_results.csv").open(encoding="utf-8-sig") as f:
        cosine = next(float(r["ndcg5"]) for r in csv.DictReader(f)
                      if r["date"]=="2019-11-12" and r["method"]=="Cosine")
    fig,axes = plt.subplots(2,3,figsize=(10,5.5),sharex=True,sharey="row")
    fig.subplots_adjust(left=.083,right=.98,top=.838,bottom=.145,wspace=.083,hspace=.16)
    limit = max(len(v["validation"]) for v in logs.values())
    for c,(mode,title) in enumerate(folds):
        axes[0,c].set_title(title,fontproperties=font(11.5,True),pad=8)
        axes[1,c].axhline(cosine,color="#555",lw=1,ls=(0,(4,3)),zorder=1)
        for s,color,mark in zip(seeds,colors,markers):
            log = logs[mode,s]
            points = log["validation"]
            xx = np.arange(1,len(points)+1)
            for r,y in enumerate([[p["loss"] for p in points],[p["metrics"][0] for p in points]]):
                ax = axes[r,c]
                ax.plot(xx,y,marker=mark,markersize=3.6,lw=1.5,color=color,alpha=.92,
                        markeredgewidth=.55,markeredgecolor="white")
                if r:
                    best = log["selected_epoch"]
                    ax.scatter([best],[y[best-1]],facecolors="none",edgecolors=color,lw=1.05,s=83,zorder=5)
        for ax in axes[:,c]:
            ax.set_axisbelow(True)
            ax.grid(axis="y",ls=":",alpha=.64,lw=.65)
            ax.set_xlim(.6,limit+.4)
            ax.set_xticks(np.arange(1,limit+1,1 if limit<13 else 2))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(direction="out",length=3)
        axes[1,c].set_xlabel("训练轮次",fontproperties=font(10))
    axes[0,0].set_ylabel("训练损失",fontproperties=font(10,True))
    axes[1,0].set_ylabel("验证集 nDCG@5",fontproperties=font(10,True))
    axes[1,0].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    h = [Line2D([],[],color=c,marker=m,lw=1.5,markersize=4,label=str(s))
         for c,m,s in zip(colors,markers,seeds)]
    h.append(Line2D([],[],color="#555",ls="--",lw=1,label="余弦基线"))
    h.append(Line2D([],[],color="#555",ls="none",marker="o",mfc="none",ms=7,label="各自最佳轮"))
    fig.legend(handles=h,loc="upper center",bbox_to_anchor=(.53,.999),ncol=5,
               prop=font(8.7),columnspacing=1.3,handlelength=1.9,frameon=False)
    fig.text(.54,.024,"11 月 9—11 日训练，12 日验证。各条曲线截至触发早停或达到轮次上限。",
             fontproperties=font(8.5),ha="center",color="#505050")
    for ext in ("png","pdf"):
        fig.savefig(BASE/("learning_curves."+ext),dpi=235,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    chart()
