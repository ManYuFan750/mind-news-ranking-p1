"""固定树模型配置后拟合至 12 日，按展示配对比较 13 日的完整列表。"""
import csv
import json
import numpy as np
import lightgbm as lgb
from tree_screen import (HERE, DATES, SEED, MODELS, NAMES, read_json, plan_hash,
                         options, fit_tree, score, m2, get_rows, matrix, digest, Fold,
                         per_list, METRICS)
from rank_metrics import paired_ci
from rank_evidence import contributions


def difference(a, b, u):
    delta = a-b
    d = delta[:, 0]
    return dict(gap=delta.mean(0).tolist(), ci=paired_ci(delta, u).tolist(),
                better=int((d>1e-12).sum()), worse=int((d< -1e-12).sum()),
                equal=int((abs(d)<=1e-12).sum()))


def subset_auc(f, mask, scores):
    # 只在组内同时出现正负例的展示上计算该组 AUC。
    n = np.add.reduceat(mask, f.pt[:-1], dtype=int)
    k = np.add.reduceat(mask & f.yt, f.pt[:-1], dtype=int)
    ok = (k>0) & (k<n)
    keep = mask & np.repeat(ok, np.diff(f.pt))
    ptr = np.r_[0, n[ok].cumsum()]
    auc = {key: float(per_list(f.yt[keep], v[keep], ptr)[:, 1].mean())
           for key, v in scores.items()}
    return dict(n=int(ok.sum()), auc=auc)


def main():
    cfg = read_json("tree_selection.json")
    assert cfg["plan"] == plan_hash() and cfg["features"] == NAMES
    assert cfg["version"] == lgb.__version__ and list(METRICS) == cfg["metric_order"]
    rows, *aux = get_rows((*DATES, "2019-11-13"))
    assert digest(rows[:19321]) == cfg["sample"]
    x = matrix(rows, *aux)
    f = Fold(rows, x, "2019-11-13", make_pairs=False)
    assert (f.i, len(f.users), len(set(f.users)), len(f.yt), f.yt.sum()) == (19321,6327,4220,249408,9618)
    ids = [r[0] for r in f.target]
    with (HERE/"heat_impressions.csv").open(encoding="utf-8-sig") as h:
        old = list(csv.DictReader(h))
    assert ids == [r["impression_id"] for r in old]
    size = np.diff(f.pt)
    empty = np.array([not r[3] for r in f.target])
    unseen = ~np.isin(f.users, f.u)
    cold = f.raw[:, 7] == 1
    for name, v in (("n",size), ("empty_history",empty), ("unseen_reader",unseen),
                    ("new_news",np.add.reduceat(cold,f.pt[:-1],dtype=int)),
                    ("n_clicks",np.add.reduceat(f.yt,f.pt[:-1],dtype=int))):
        assert np.array_equal(v,[int(r[name]) for r in old]), name
    raw, scores = {}, {}
    raw["M2"], scores["M2"] = m2(f)
    base = per_list(f.yt, scores["M2"], f.pt)
    np.testing.assert_allclose(base[:,0], [float(r["Final_ndcg5"]) for r in old], rtol=0, atol=1e-11)
    prev = read_json("heat_results.json")["samples"]["all"]["metrics"]["Final"]
    np.testing.assert_allclose(base.mean(0), prev, rtol=0, atol=1e-11)
    print("M2",base.mean(0),flush=True)

    def predict(kind, seed):
        h = cfg["selected"][kind]
        assert cfg["options"][kind] == options(kind,h["leaves"])
        model = fit_tree(f,kind,h["leaves"],h["trees"],seed=seed)
        return score(f,model,h["trees"])

    vals = {"M2":base}
    for kind in MODELS:
        raw[kind], scores[kind] = predict(kind, SEED)
        vals[kind] = per_list(f.yt, scores[kind], f.pt)
        print(kind, vals[kind].mean(0),flush=True)
    assert all(np.isfinite(a).all() for a in vals.values())
    stats = {k:a.mean(0).tolist() for k,a in vals.items()}
    checks = {SEED:stats["LambdaMART"]}
    for seed in (8128,8129):
        _, v = predict("LambdaMART",seed)
        checks[seed] = per_list(f.yt, v, f.pt).mean(0).tolist()
        print(seed,checks[seed],flush=True)
    pairs = {a+"-"+b:difference(vals[a],vals[b],f.users)
             for a,b in (("GBDT","M2"),("LambdaMART","M2"),("LambdaMART","GBDT"))}
    masks = dict(empty_history=empty,with_history=~empty,unseen_reader=unseen,
                 seen_reader=~unseen,up_to_5=size<=5,from_6_to_20=(size>=6)&(size<=20),over_20=size>20)
    groups = {k:dict(n=int(mask.sum()), ndcg5={m:float(a[mask,0].mean()) for m,a in vals.items()})
              for k,mask in masks.items()}
    news = {k:subset_auc(f,mask,scores) for k,mask in (("cold",cold),("warm",~cold))}
    dcg = {k:contributions(v,f.yt,cold,f.pt).mean(0).tolist() for k,v in scores.items()}
    record = dict(sample=digest(rows), plan=cfg["plan"], fitted=f.i, train_rows=len(f.y),
                  test=len(ids), test_rows=len(f.yt), users=len(set(f.users)), clicks=int(f.yt.sum()),
                  metric_order=METRICS, metrics=stats, contrast=pairs, groups=groups,
                  before_ties={k:per_list(f.yt,s,f.pt).mean(0).tolist() for k,s in raw.items()},
                  within=news, contribution_columns=["cold_ndcg5","warm_ndcg5","expected_top5_hits"],
                  contributions=dcg, lambda_shuffle=checks)
    (HERE/"tree_results.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf8")
    with (HERE/"tree_impressions.csv").open("w",encoding="utf-8-sig",newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["impression_id"]+[m+"_"+k for m in vals for k in METRICS])
        writer.writerows(zip(ids,*np.column_stack(list(vals.values())).T))
    # 本地复核用的预测，未打包。
    np.savez_compressed(HERE/"tree_13.npz",ptr=f.pt,labels=f.yt,users=f.users,ids=np.array(ids),
                        cold=cold,**scores)
    print("paired contrasts",pairs,flush=True)


if __name__ == "__main__":
    main()
