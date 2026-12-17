"""只用 9–12 日。在验证之前约定的同一网格中按日期等权选择。"""
import csv
import json
import hashlib
import time

from heat_models import (HERE, DATES, BLOCK, LOSSES, GRID, Fold, get_rows, digest, matrix)
from rank_metrics import per_list


def main():
    t=time.monotonic()
    rows, news, lookup, vec = get_rows(DATES)
    x=matrix(rows,news,lookup,vec)
    assert len(rows)==19321 and len(x)==688350
    trials = {(k,o,r):dict(block=k,loss=o,penalty=r)
              for k in BLOCK for o in LOSSES for r in GRID}
    for date in DATES[-2:]:
        f=Fold(rows,x,date)
        for key,trial in trials.items():
            pred,_=f.model(*key)
            trial["ndcg5_"+date[-2:]]=float(per_list(f.yt,pred,f.pt)[:,0].mean())
        print("validated",date,"training",f.i,"validation",len(f.target),
              f"{time.monotonic()-t:.1f}s",flush=True)
        del f
    for trial in trials.values():
        trial["mean"] = (trial["ndcg5_11"]+trial["ndcg5_12"])/2
    ordered=sorted(trials.values(),key=lambda v:(-v["mean"],BLOCK[v["block"]],
                                                LOSSES.index(v["loss"]),-v["penalty"]))
    with (HERE/"screen.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer=csv.DictWriter(fh,fieldnames=ordered[0].keys())
        writer.writeheader()
        writer.writerows(ordered)
    report={"train_through":DATES[-1],"sample":digest(rows),"plan_sha256":hashlib.sha256(
        (HERE/"selection_plan.md").read_text(encoding='utf8').encode()).hexdigest(),
        "selected":ordered[0],"trials":ordered}
    (HERE/"selection.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("selected",ordered[0])


if __name__=="__main__":
    main()
