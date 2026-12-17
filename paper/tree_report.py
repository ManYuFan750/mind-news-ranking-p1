"""汇总九项方法，绘制 M2 在同一批展示上相对三个对照的得分变化。"""
import csv
import json
import numpy as np
from figures import HERE, OUT, cn, export, YELLOW, RED, INK, plt


def read(file):
    return json.loads((HERE/file).read_text(encoding="utf8"))


def table(screen, results):
    with (HERE/"rank_results.csv").open(encoding="utf-8-sig") as h:
        prior = {(r["method"], r["date"][-2:]): r for r in csv.DictReader(h)}
    keys = results["metric_order"]
    assert keys == ["ndcg5","auc","mrr","ndcg10"]
    names = {"Random":"随机排序", "Popularity":"平滑热度", "Cosine":"语义余弦",
             "M0":r"$M_0$（热度与类别）", "M1":r"$M_1$（加入语义）",
             "NRMS":"NRMS（标题与历史）", "GBDT":"GBDT（逐篇分类）",
             "LambdaMART":"LambdaMART（组内排序）", "M2":r"$M_2$（线性排序）"}
    values = {}
    for k in names:
        if k in results["metrics"]:
            ref = (screen["folds"]["2019-11-12"]["M2"][0] if k=="M2" else
                   screen["selected"][k]["ndcg5_12"])
            values[k] = [ref,*results["metrics"][k]]
        else:
            values[k] = [float(prior[k,"12"]["ndcg5"]), *[float(prior[k,"13"][m]) for m in keys]]
    best = np.max(list(values.values()),axis=0)
    lines = []
    with (HERE/"ranking_all.csv").open("w", encoding="utf-8-sig",newline="") as h:
        w = csv.writer(h)
        w.writerow(["method","ndcg5_12",*[k+"_13" for k in keys]])
        for k,v in values.items():
            w.writerow([k,*v])
            fields = [r"\textbf{"+f"{x:.4f}"+"}" if x==b else f"{x:.4f}" for x,b in zip(v,best)]
            lines.append(" & ".join([names[k],*fields])+r" \\")
    (HERE/"tree_ranking.tex").write_text("\n".join(lines)+"\n",encoding="utf8")


def decompose(results, parts):
    # 统一方向为 M2 减对照。反向时区间的上下限一起交换。
    base = read("heat_results.json")["contributions"]
    diff = np.asarray(base["values"]["Final"])-np.asarray(base["values"]["M1"])
    series = [("M1",diff[:2],np.array(base["ci"])[:,3])]
    for k in ("GBDT","LambdaMART"):
        d = -np.array(parts[k]["gap"])[:2]
        ci = -np.array(results["contrast"][k+"-M2"]["ci"])[::-1,0]
        assert abs(sum(d)+results["contrast"][k+"-M2"]["gap"][0])<1e-11
        series.append((k,d,ci))
    with (HERE/"tree_gain.csv").open("w",encoding="utf-8-sig",newline="") as h:
        w = csv.writer(h)
        w.writerow(["comparator","M2_minus_cold","M2_minus_warm","net","lower","upper"])
        w.writerows([[k,*d,sum(d),*ci] for k,d,ci in series])
    fig = plt.figure(figsize=(6.40,1.62),facecolor="white")
    ax = fig.add_axes([.176,.201,.447,.604])
    ax.set_axisbelow(True)
    ax.set_xlim(-.020,.040)
    ax.set_ylim(-.5,2.5)
    ax.grid(axis="x",linestyle="--",color="#D6D6D6",lw=.65)
    ax.axvline(0,color=INK,lw=.85)
    y = np.arange(2,-1,-1)
    for j,(name,color) in enumerate([("此前零曝光",YELLOW),("此前有曝光",RED)]):
        ax.barh(y+.17-.34*j,[d[j] for _,d,_ in series],height=.315,color=color,
                edgecolor=INK,linewidth=.7,label=name)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.015),prop=cn(9.2,True),frameon=False,
              borderaxespad=0,handlelength=1.4,columnspacing=1.7,handletextpad=.55,ncol=2)
    ax.set_yticks(y,[r"$M_1$","GBDT","LambdaMART"],fontsize=10)
    ax.tick_params(axis="y",length=0,pad=5)
    ax.set_xticks(np.arange(-2,5)/100,["−0.02","−0.01","0","0.01","0.02","0.03","0.04"],fontsize=9.0)
    for x,txt in [(.079,"对照模型"),(.703,"净增量"),(.884,"95% 区间")]:
        fig.text(x,.897,txt,ha="center",va="center",fontproperties=cn(9.4,True))
    for i,(_,d,ci) in enumerate(series):
        yy=.201+.604*(2.5-i)/3
        fig.text(.703,yy,f"{sum(d):+.5f}",ha="center",va="center",fontsize=9.5,fontweight="bold")
        bounds=f"[{ci[0]:.5f}, {ci[1]:.5f}]".replace("-","−")
        fig.text(.884,yy,bounds,ha="center",va="center",fontsize=9.0)
    OUT.mkdir(exist_ok=True)
    export(fig,ax,"tree_gain")


if __name__=="__main__":
    stats = read("tree_results.json")
    table(read("tree_selection.json"),stats)
    decompose(stats,read("tree_diagnostics.json"))
