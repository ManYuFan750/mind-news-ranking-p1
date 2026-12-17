"""固定选择后比较 13 日。各方法均使用同一批未截断列表。"""
import csv
import json
import hashlib
import numpy as np
from heat_models import HERE, DATES, COLUMNS, BLOCK, Fold, matrix, get_rows, digest
from rank_metrics import per_list, paired_ci, METRICS
from rank_evidence import contributions
from cold_ties import selected, tie_ranks

DAY = "2019-11-13"


def load_json(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def contrast(a,b,users):
    diff = a-b
    v=diff[:,0]
    return dict(gap=diff.mean(0).tolist(), ci=paired_ci(diff,users).tolist(),
                better=int((v>1e-12).sum()),worse=int((v< -1e-12).sum()),
                same=int((abs(v)<=1e-12).sum()))


def within(f,scores,mask):
    n = np.add.reduceat(mask,f.pt[:-1],dtype=int)
    k = np.add.reduceat(mask & f.yt,f.pt[:-1],dtype=int)
    ok = (k>0)&(k<n)
    cond = mask & np.repeat(ok,np.diff(f.pt))
    ptr = np.r_[0,n[ok].cumsum()]
    res={key:per_list(f.yt[cond],v[cond],ptr) for key,v in scores.items()}
    summary=dict(n=int(ok.sum()),users=len(set(f.users[ok])),
                 auc={key:v[:,1].mean() for key,v in res.items()})
    for key in ['M1','T','C']:
        summary['final_minus_'+key]=contrast(res['Final'],res[key],f.users[ok])
    summary['recent_minus_pop']=contrast(res['Recent'],res['Popularity'],f.users[ok])
    summary['text_minus_pop']=contrast(res['PublicText'],res['Popularity'],f.users[ok])
    return summary


def main():
    cfg=load_json("selection.json")
    tie=load_json("tie_validation.json")
    assert cfg["train_through"]==DATES[-1] and len(cfg['trials'])==36
    assert cfg["plan_sha256"]==hashlib.sha256((HERE/"selection_plan.md").read_text(encoding='utf8').encode()).hexdigest()
    best=cfg["selected"]
    assert best==max(cfg["trials"],key=lambda t:t["mean"])
    assert tie['use_fallback']==all(t['gap']>0 for t in tie['validation'].values())
    rows,*aux=get_rows((*DATES,DAY))
    assert digest(rows[:19321])==cfg['sample']
    x=matrix(rows,*aux)
    f=Fold(rows,x,DAY)
    baseline=np.load(HERE/'linear_13.npz',allow_pickle=False)
    assert np.array_equal(baseline['ids'],[r[0] for r in f.target])
    assert np.array_equal(f.pt,baseline['ptr']) and np.array_equal(f.yt,baseline['labels'])
    history=np.array([len(r[3]) for r in f.target])
    old=set(r[1] for r in rows[:f.i])
    fresh=np.array([u not in old for u in f.users])
    cold=f.raw[:,7]==1
    assert np.array_equal(cold,baseline["is_new"])
    cache={}
    coefs={}
    def score(name,block,loss,penalty,exclude=()):
        key=block,loss,penalty,exclude
        if key not in cache:
            cache[key]=f.model(block,loss,penalty,exclude)
        s,b=cache[key]
        coefs[name]=dict(block=block,loss=loss,penalty=penalty,omit=exclude,beta=b.tolist())
        return s
    k,o,r=selected(best)
    scores={key:baseline[key] for key in ["Popularity","M0","M1"]}
    scores["Recent"]=f.raw[:,5]
    scores["PublicText"]=f.raw[:,8]
    scores["B_penalty"]=score("B_penalty","B","pair",r)
    for variant in BLOCK:
        scores[variant]=score(variant,variant,o,r)
    for loss in ("pair","list","separate"):
        scores["loss_"+loss]=score("loss_"+loss,k,loss,r)
    scores["base_selected"]=scores[k]
    def fallback(s):
        return tie_ranks(f,s) if tie["use_fallback"] else s.copy()
    scores["Final"]=fallback(scores[k])
    scores["no_private_cos"]=fallback(score("no_private_cos",k,o,r,("cosine","first_day_cosine")))
    scores["no_recency"]=fallback(score("no_recency",k,o,r,("recent_lift","log_recent_exposure")))
    scores["no_lift"]=fallback(score("no_lift",k,o,r,("recent_lift",)))
    scores["no_cold_flag"]=fallback(score("no_cold_flag",k,o,r,("first_day",)))
    scores["no_recent_count"]=fallback(score("no_recent_count",k,o,r,("log_recent_exposure",)))
    scores["no_heat_block"]=fallback(score("no_heat_block","B",o,r))
    mats={k:per_list(f.yt,s,f.pt) for k,s in scores.items()}
    assert np.array_equal(mats['Final'][history>0],mats[k][history>0])
    assert np.isclose(mats['M1'][:,0].mean(),0.3373862568686352)
    users=f.users
    summaries={}
    for label,mask in [('all',history>=0),('empty',history==0),('history',history>0),
                       ('unseen_user',fresh),('known_user',~fresh),
                       ('single_click',np.add.reduceat(f.yt,f.pt[:-1],dtype=int)==1),
                       ('multi_click',np.add.reduceat(f.yt,f.pt[:-1],dtype=int)>1)]:
        summaries[label]=dict(n=int(mask.sum()),users=len(set(users[mask])),
            metrics={key:mat[mask].mean(0).tolist() for key,mat in mats.items()},
            versus_M1=contrast(mats["Final"][mask],mats["M1"][mask],users[mask]),
            tie_vs_no_tie=contrast(mats["Final"][mask],mats[k][mask],users[mask]))
    pairs=[("B_penalty","M1"),("B","B_penalty"),("T","B"),("C","T"),("X","C"),
           ("loss_separate","loss_list"),("loss_separate","loss_pair")]
    pairs.extend(("Final",q) for q in ("no_private_cos","no_recency","no_lift","no_cold_flag","no_recent_count","no_heat_block"))
    compare={a+"-"+b:contrast(mats[a],mats[b],users) for a,b in pairs}
    limited={q:scores[q] for q in ("Popularity","Recent","PublicText","M1","B","T","C","X","Final","no_private_cos")}
    news=within(f,limited,cold)
    warm=within(f,limited,~cold)
    cold_ids={j for j,flag in zip((s for row in f.target for s in row[4]),cold) if flag}
    news.update(articles=len(cold_ids),exposures=int(cold.sum()),clicks=int(f.yt[cold].sum()))
    values={lab:contributions(scores[lab],f.yt,cold,f.pt) for lab in ("M1","T","Final")}
    z=values["Final"]-values["M1"]
    detail=dict(columns=["cold_ndcg5","warm_ndcg5","clicks_at_five"],
                values={k:t.mean(0).tolist() for k,t in values.items()},
                ci=paired_ci(np.column_stack([z,z[:,0]+z[:,1]]),users).tolist())
    out=dict(metric_order=METRICS,selected=best,tie=tie,columns=COLUMNS,center=f.mu.tolist(),scale=f.sd.tolist(),
             models=coefs,samples=summaries,cold=news,warm=warm,pairs=compare,contributions=detail)
    (HERE/"heat_results.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    with (HERE/"heat_metrics.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer=csv.writer(fh)
        writer.writerow(["sample","n","users","model",*METRICS])
        for sample,rp in summaries.items():
            for key,metric in rp['metrics'].items():
                writer.writerow([sample,rp["n"],rp["users"],key,*metric])
    with (HERE/"heat_impressions.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer=csv.writer(fh)
        writer.writerow(["impression_id","empty_history","unseen_reader","new_news","n","n_clicks",
                         *[key+"_ndcg5" for key in mats]])
        for i,row in enumerate(f.target):
            a,b=f.pt[i:i+2]
            writer.writerow([row[0],int(history[i]==0),int(fresh[i]),int(cold[a:b].sum()),b-a,
                             int(f.yt[a:b].sum()),*[q[i,0] for q in mats.values()]])
    print("selected",best,"tie",tie["use_fallback"])
    for name in ("all","empty","unseen_user"):
        q=summaries[name]
        print(name,q["n"],q["metrics"]["M1"][0],q["metrics"]["Final"][0],
              np.array(q["versus_M1"]["ci"])[:,0])
    print("cold auc",news["auc"])


if __name__=='__main__':
    main()
