"""生成新闻类别、相似度和按日实体核对的矢量 PDF 与 PNG。"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
# 参考 Kieu et al. (2025) arXiv:2504.20452 图 4 的颜色和绘图风格。
YELLOW, RED, INK = "#F8E08E", "#920A2B", "#262626"
def cn(size, bold=False):
    return FontProperties(fname="C:/Windows/Fonts/"+("msyhbd.ttc" if bold else "msyh.ttc"),size=size)


plt.rcParams.update({
    "pdf.fonttype":42, "ps.fonttype":42, "font.family":"DejaVu Sans",
    "font.size":10, "axes.edgecolor":INK, "axes.linewidth":.95,
    "xtick.color":INK, "ytick.color":INK, "xtick.major.width":.82, "axes.unicode_minus":False,
    "ytick.major.width":.82, "xtick.major.size":3, "ytick.major.size":3, "text.color":INK,
})
SERIES = [('unseen',YELLOW,'历史中未点击过该子类'), ('seen',RED,'历史中点击过该子类')]


def frame(height, label="点击率（%）"):
    fig=plt.figure(figsize=(5.72,height),facecolor="white")
    ax=fig.add_axes([.111,.35/height,.873,1-.45/height])
    ax.set_ylabel(label, fontproperties=cn(10.6,True), labelpad=4)
    ax.set_ylim(0,10)
    ax.set_yticks(np.arange(0,11,2))
    ax.tick_params(axis="y",labelsize=9.2)
    ax.tick_params(axis="x", length=0,pad=6)
    ax.set_axisbelow(True)
    return fig,ax


def export(fig,ax,name,loc=None):
    if loc:
        box=ax.legend(loc=loc,prop=cn(8.6),edgecolor="#CCCCCC",framealpha=1.,
                      borderaxespad=.48,labelspacing=.27,handletextpad=.55,
                      handlelength=1.8,borderpad=.43)
        box.get_frame().set_linewidth(.7)
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None, "ModDate":None})
    fig.savefig(OUT/(name+".png"),dpi=360)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    d=json.loads((HERE/"summary.json").read_text(encoding="utf8"))
    cats=[v for k,v in d["by_category"].items() if k not in ("rest","total")]
    assert len(cats)==5
    fig,ax=frame(2.54)
    x=np.arange(len(cats))
    width=.35
    for j,(k,color,name) in enumerate(SERIES):
        bar=ax.bar(x+(j-.5)*width,[100*z[k]["ctr"] for z in cats],
                   width=width,color=color,edgecolor="black",linewidth=.75,label=name)
        ax.bar_label(bar,fmt="%.2f",padding=2.1,fontsize=8.6)
    ax.set_xlim(-.60,4.60)
    ax.set_xticks(x,[v["label"] for v in cats],fontproperties=cn(10.2,True))
    export(fig,ax,"category_history","upper right")

    fig,ax=frame(2.43)
    x=np.arange(4)
    ax.grid(True,linestyle="--",linewidth=.73,color="#D9D9D9")
    for j,(k,color,name) in enumerate(SERIES):
        rates=[100*q[k]["ctr"] for q in d["quartiles"]]
        ax.plot(x,rates, lw=1.66,marker=['o','s'][j],markersize=6.3,color=color,
                markeredgewidth=.63,markeredgecolor=['#BF963B',RED][j], label=name)
        for i,val in enumerate(rates):
            ax.annotate(f"{val:.2f}",(i,val),xytext=(0,6.6 if j else -7.4),
                        textcoords='offset points',ha="center",va='bottom' if j else 'top',fontsize=9.1,
                        bbox=dict(pad=.55,fc='white',ec='none'))
    ax.set_xlim(-.27,3.27)
    ax.set_xticks(x,["Q1（最低）","Q2","Q3","Q4（最高）"],fontproperties=cn(9.9,True))
    export(fig,ax,"similarity_history","upper left")

    # 只比较完全相同的 149 个“日期 × 新闻对”组，避免两类分组数不同。
    report=json.loads((HERE/'paired_choice.json').read_text(encoding='utf8'))
    checks=report['choices']
    days=sorted(k for k in checks['complete'] if k!='all')
    assert all(checks['complete'][k]['n']==checks['disjoint_on_complete'][k]['n'] for k in days)
    fig,ax=frame(2.54,'平均相似度差')
    ax.set_position([.157,.194,.828,.772])
    ax.set_yticks([-.01,0,.01,.02,.03],['−0.01','0','0.01','0.02','0.03'])
    ax.set_ylim(-.010,.034)
    ax.set_xlim(-.57,3.57)
    ax.grid(axis='y',ls='--',linewidth=.7,color='#D9D9D9')
    ax.axhline(0,color=INK,lw=1)
    x=np.arange(4)
    for j,(key,legend,color) in enumerate([('disjoint_on_complete','历史至少一篇有标注',YELLOW),
                                          ('complete','历史每篇均有标注',RED)]):
        a=[checks[key][d]['avg'] for d in days]
        bars=ax.bar(x+(j-.5)*.38,a,width=.38,color=color,edgecolor='black',linewidth=.74,label=legend)
        ax.bar_label(bars,labels=[f'{q:.4f}'.replace('-','−') for q in a],padding=2,fontsize=8.65)
    ax.set_xticks(x,[f"11 月 {int(d[-2:])} 日\n（{checks['complete'][d]['n']} 组）" for d in days],fontproperties=cn(8.4,True))
    legend=ax.legend(loc='upper center',ncol=2,prop=cn(8.25),edgecolor="#CCCCCC",framealpha=1.,
                     borderaxespad=.3,handlelength=1.7,handletextpad=.46,borderpad=.33,columnspacing=1.4)
    legend.get_frame().set_linewidth(.7)
    export(fig,ax,'entity_coverage')


if __name__=="__main__":
    main()
