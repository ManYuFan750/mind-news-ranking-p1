"""由筛选、训练与配对指标生成正文表格及零曝光贡献分解。"""
import csv
import json
import numpy as np
from figures import cn, export, OUT, YELLOW, RED, INK, plt
from rank_data import HERE
from heat_models import BLOCK, LOSSES


def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def draw(data):
    c=data['contributions']
    delta=np.array(c['values']['Final'])-c['values']['M1']
    mean=np.r_[delta[:2],delta[:2].sum()]
    lo,hi=np.array(c['ci'])[:,[0,1,3]]
    assert np.isclose(mean[2],data['samples']['all']['versus_M1']['gap'][0])
    fig=plt.figure(figsize=(5.92,1.64),facecolor='white')
    ax=fig.add_axes([.205,.203,.777,.763])
    ax.set_xlim(-.016,.016)
    ax.set_ylim(-.5,2.5)
    ax.grid(axis='x',linestyle='--',color='#D6D6D6',lw=.7)
    ax.set_axisbelow(True)
    ax.axvline(0,color=INK,lw=.9)
    ax.set_yticks([2,1,0],['此前零曝光','此前有曝光','总体净变化'],fontproperties=cn(10.4,True))
    ax.set_xticks(np.arange(-.0151,.0155,.005)+.0001,
                  ['−0.015','−0.010','−0.005','0','0.005','0.010','0.015'])
    ax.tick_params(axis='x',labelsize=9.3)
    for i,v in enumerate(mean):
        y=2-i
        ax.barh(y,v,height=.51,color=YELLOW,edgecolor=INK,linewidth=.8)
        ax.errorbar(v,y,xerr=[[v-lo[i]],[hi[i]-v]],fmt='o',color=RED,ms=5.4,
                    capsize=4.2,capthick=1.4,lw=1.65)
        ax.text(-.004 if v>0 else .004,y,f'{v:+.5f}'.replace('-','−'),
                ha='center',va='center',fontsize=10.3,fontweight='bold')
    OUT.mkdir(exist_ok=True)
    export(fig,ax,"heat_gain")


def main():
    rec=load('heat_results.json')
    best=rec["selected"]
    assert (best["block"],best["loss"],best["penalty"])==("T","separate",.01)
    scores=list(csv.DictReader((HERE/"rank_results.csv").open(encoding="utf-8-sig")))
    old={r['method']:r for r in scores if r['date'].endswith('13')}
    day12={r['method']:float(r['ndcg5']) for r in scores if r['date'].endswith('12')}
    check=rec["tie"]["validation"]["2019-11-12"]
    assert rec["tie"]["use_fallback"] and len(old)==6
    final12=best["ndcg5_12"]+check["gap"]*check["n"]/6836
    labels=["随机排序","平滑热度","语义余弦",r"$M_0$（热度与类别）",r"$M_1$（加入语义）","NRMS（标题与历史）"]
    table=[]
    for k,label in zip(old,labels):
        vals=[day12[k],*[float(old[k][m]) for m in rec["metric_order"]]]
        table.append(label+" & "+" & ".join(f"{v:.4f}" for v in vals)+r" \\")
    vals=[final12,*rec["samples"]["all"]["metrics"]["Final"]]
    table.append(r"$M_2$（筛选后） & "+" & ".join(r"\textbf{"+f"{v:.4f}"+"}" for v in vals)+r" \\")
    (HERE/"heat_ranking.tex").write_text("\n".join(table)+"\n",encoding="utf8")
    grid=load("selection.json")["trials"]
    groups=["原五项","加近期热度与首日标记","再加首日文本分","再加首日与余弦的交互"]
    with (HERE/"heat_grid.csv").open("w",newline="",encoding="utf-8-sig") as h:
        w=csv.writer(h)
        w.writerow(["特征组合","配置",*LOSSES])
        for label,code in zip(groups,BLOCK):
            w.writerow([label,code,*[max(u['mean'] for u in grid if u['block']==code and u['loss']==q)
                                    for q in LOSSES]])
    draw(rec)
    print('\n'.join(table))


if __name__=="__main__":
    main()
