"""核对同一批展示内的个体历史与语义特征对照，生成正文结果和补充表。"""
import csv
import json
import numpy as np
from figures import HERE, OUT, cn, plt, RED, INK, YELLOW, export


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def records(name):
    with (HERE/name).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def write_tex(name, rows):
    lines = [" & ".join(row)+r" \\" for row in rows]
    (HERE/name).write_text("\n".join(lines)+"\n",encoding="utf8")


def draw(rows):
    # 横轴不截断区间，文字列并列给出未缩放的差值和区间。
    fig=plt.figure(figsize=(6.32,1.92),facecolor="white")
    ax=fig.add_axes([.291,.181,.317,.645])
    ax.set_xlim(-.006,.038)
    ax.set_ylim(-.48,3.48)
    ax.grid(axis="x",color="#d6d6d6",ls="--",lw=.65)
    ax.set_axisbelow(True)
    ax.axvline(0,color=INK,lw=.95)
    ax.axhline(1.5,ls=":",color="#aaa",lw=.7)
    ax.set_yticks([])
    ax.set_xticks([0,.01,.02,.03],["0","0.01","0.02","0.03"],fontsize=9.3)
    for x,l in ((.144,"比较内容"),(.449,"nDCG@5 差值"),(.684,"估计值"),(.884,"95% 区间")):
        fig.text(x,.921,l,ha="center",va="center",fontproperties=cn(9.4,True))
    for i,(label,first,second,d,lo,hi) in enumerate(rows):
        y=3-i
        h=.181+.645*(y+.48)/3.96
        ax.errorbar(d,y,xerr=[[d-lo],[hi-d]],fmt="o",ms=6.7,mec=INK,mew=.85,mfc=YELLOW,
                    color=RED,elinewidth=1.75,capsize=3.5,capthick=1.3,zorder=3)
        fig.text(.014,h,label.replace("M₁","$M_1$").replace("M₂","$M_2$").replace("M₀","$M_0$"),ha="left",va="center",fontproperties=cn(9.4))
        fig.text(.684,h,f"{d:+.5f}",ha="center",va="center",fontsize=9.5,fontweight="bold")
        fig.text(.884,h,f"[{lo:.5f}, {hi:.5f}]".replace("-", "−"),ha="center",va="center",fontsize=9.1)
    OUT.mkdir(exist_ok=True)
    export(fig,ax,"semantic_gain")


def history_table():
    """两行使用完全相同的展示。替代历史在同日有历史的其他读者之间等权。"""
    groups = read("history_check.json")["comparisons"]
    common, within = [groups[k]["total"] for k in ("common","within")]
    assert (common["n"],common["users"]) == (within["n"],within["users"]) == (9852,5455)
    rows = []
    for name,rec in [("全部正负对",common),("同一子类内的正负对",within)]:
        total = rec["n"]
        assert abs(rec["own"]-rec["other"]-rec["difference"])<1e-12
        assert rec["positive"]+rec["negative"]==total
        rows.append([name,f'{total:,}',f'{rec["own"]:.4f}',f'{rec["other"]:.4f}',
                     f'{rec["difference"]:.4f}',f'{100*rec["positive"]/total:.1f}'])
    write_tex("history_match.tex",rows)


def main():
    history_table()
    rec=read("heat_results.json")
    s=rec["samples"]["all"]
    p=rec["pairs"]
    first=read("rank_contrasts.json")["contrasts"]["2019-11-13"]["M1-M0"]
    specs=[("M₁ 相对 M₀ 加入余弦","M1","M0",first),
           ("M₂ 保留个人余弦","Final","no_private_cos",p["Final-no_private_cos"]),
           ("M₂ 保留三项热度变量","Final","no_heat_block",p["Final-no_heat_block"]),
           ("M₂ 相对 M₁ 整体调整","Final","M1",s["versus_M1"])]
    metrics=s["metrics"]
    assert rec["metric_order"]==["ndcg5","auc","mrr","ndcg10"]
    raw=records("heat_impressions.csv")
    assert len(raw)==len({r["impression_id"] for r in raw})==6327
    rows=[]
    for label,a,b,c in specs:
        d=float(np.mean([float(r[a+"_ndcg5"])-float(r[b+"_ndcg5"]) for r in raw]))
        assert abs(metrics[a][0]-metrics[b][0]-d)<1.e-11
        assert abs(c.get("mean",c.get("gap"))[0]-d)<1.e-11
        rows.append((label,a,b,d,c["ci"][0][0],c["ci"][1][0]))
    with (HERE/"semantic_gain.csv").open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.writer(h)
        w.writerow(["comparison","first","second","difference","lower","upper"])
        w.writerows(rows)
    draw(rows)
    models=[("M0",r"$M_0$","历史热度与类别偏好"),("M1",r"$M_1$","加入个人余弦"),
            ("Final",r"$M_2$","筛选后的初始模型"),
            ("no_private_cos",r"$M_2$","移除个人余弦后重训"),
            ("no_heat_block",r"$M_2$","移除新增热度变量后重训")]
    write_tex("semantic_scores.tex",[[name,label,*[f"{v:.5f}" for v in metrics[key]]]
                                    for key,name,label in models])
    grid=records("heat_grid.csv")
    write_tex("linear_grid.tex",[[row["特征组合"],*[f"{float(row[k]):.5f}" for k in ("pair","list","separate")]]
                                  for row in grid])
    trees=read("tree_selection.json")["selected"]
    before=[rec["selected"]["ndcg5_"+day]+a["gap"]*a["n"]/n
            for day,n in (("11",6712),("12",6836))
            for a in [rec["tie"]["validation"]["2019-11-"+day]]]
    methods=[(r"$M_2$","--","--",*before)]
    methods.extend((m,str(t["leaves"]),str(t["trees"]),t["ndcg5_11"],t["ndcg5_12"]) for m,t in trees.items())
    write_tex("validation_models.tex", [[k,l,t,f"{a:.5f}",f"{b:.5f}",f"{(a+b)/2:.5f}"]
                                      for k,l,t,a,b in methods])
    print("Checked 6327 impressions and wrote four comparisons.")


if __name__=="__main__":
    main()
