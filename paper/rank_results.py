"""把六个模型在两日的逐候选分数对齐，重新评估，导出论文表格。"""
import csv
import json
import numpy as np

from rank_metrics import per_list, paired_ci, METRICS
from rank_data import DAYS, HERE

MODELS = ["Random","Popularity","Cosine","M0","M1","NRMS"]
TEX = ["随机排序","平滑热度","语义余弦",r"$M_0$（热度与类别）",r"$M_1$（加入语义）","NRMS（标题与历史）"]


def evaluate(day):
    base=np.load(HERE/f"linear_{day[-2:]}.npz", allow_pickle=False)
    paper=np.load(HERE/f"nrms_{day[-2:]}.npz", allow_pickle=False)
    for key in ("ids","ptr"):
        assert np.array_equal(base[key],paper[key])
    y,ptr,users=base["labels"],base["ptr"],base["users"]
    empty=np.repeat(base["history"]==0,np.diff(ptr))
    assert np.array_equal(paper["scores"][empty],base["Popularity"][empty])
    assert len(set(base["ids"]))==len(users)
    mats = {k:per_list(y,paper["scores"] if k=="NRMS" else base[k],ptr) for k in MODELS}
    scores = {k:t.mean(0) for k,t in mats.items()}
    log=json.loads((HERE/"nrms_log.json").read_text())
    record=next(r for r in log["stages"] if r["day"]==day and r["epoch"]==log["selected_epoch"])
    assert np.allclose(record["metrics"],scores["NRMS"],atol=1e-12,rtol=0)
    stats=json.loads((HERE/"linear_results.json").read_text())["days"][day]
    for k,v in stats["metrics"].items():
        assert np.allclose(v,scores[k],atol=1e-12,rtol=0)
    for k in MODELS:
        assert np.isfinite(mats[k]).all()
    with (HERE/f"impressions_{day[-2:]}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        out=csv.writer(f)
        out.writerow(["impression_id","history_length","n","clicks"]+[k+"_ndcg5" for k in MODELS])
        for i,iid in enumerate(base["ids"]):
            a,b=ptr[i:i+2]
            out.writerow([iid,base["history"][i],b-a,y[a:b].sum(),*[mats[k][i,0] for k in MODELS]])
    contrasts={}
    for baseline in ["M0","Cosine","NRMS"]:
        d=mats["M1"]-mats[baseline]
        contrasts["M1-"+baseline]={"mean":d.mean(0).tolist(),"ci":paired_ci(d,users).tolist()}
    return {k:s.tolist() for k,s in scores.items()},contrasts


def main():
    result={day:evaluate(day) for day in DAYS[-2:]}
    with (HERE/"rank_results.csv").open("w",newline="",encoding="utf-8-sig") as f:
        out=csv.writer(f)
        out.writerow(["date","method",*METRICS])
        for day,(scores,_) in result.items():
            for k in MODELS:
                out.writerow([day,k,*scores[k]])
    with (HERE/"rank_contrasts.json").open("w",encoding="utf8") as f:
        json.dump({"metric_order":METRICS,"contrasts":{d:r[1] for d,r in result.items()}},f,indent=2)
    lines=[]
    for k,title in zip(MODELS,TEX):
        vals=[result[DAYS[-2]][0][k][0],*result[DAYS[-1]][0][k]]
        entry=[f"{x:.4f}" for x in vals]
        if k=="M1":
            entry=[r"\textbf{"+value+"}" for value in entry]
        lines.append(" & ".join([title,*entry])+r" \\")
    (HERE/"ranking.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))
    print("M1 minus NRMS",result[DAYS[-1]][1]["M1-NRMS"])


if __name__=="__main__":
    main()
