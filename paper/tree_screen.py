"""两种树在 11 和 12 日分别做时间前推验证，选择前不读 13 日记录。"""
import csv
import hashlib
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np

from heat_models import HERE, DATES, BLOCK, COLUMNS, get_rows, matrix, digest, Fold
from cold_ties import tie_ranks
from rank_metrics import per_list, METRICS

LEAVES = (5, 10, 20)
STEPS = (30, 75, 150, 240)
MODELS = ("GBDT", "LambdaMART")
SEED = 8127
THREADS = 4
WIDTH = BLOCK["T"]
NAMES = list(COLUMNS[:WIDTH])


def read_json(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def plan_hash():
    return hashlib.sha256((HERE/"tree_plan.md").read_text(encoding="utf8").encode()).hexdigest()


def options(kind, leaves):
    assert kind in MODELS
    settings = dict(boosting_type="gbdt", objective="binary" if kind=="GBDT" else "lambdarank",
                    num_leaves=leaves, learning_rate=.04, min_data_in_leaf=240,
                    lambda_l2=2., num_threads=THREADS, deterministic=True,
                    force_col_wise=True, seed=SEED, verbosity=-1, metric="None",
                    bin_construct_sample_cnt=1000000)
    if kind=="LambdaMART":
        settings.update(lambdarank_truncation_level=5, label_gain=[0,1], lambdarank_norm=True)
    return settings


def training_data(fold, kind, seed):
    ptr = fold.ptr
    size = np.diff(ptr)
    rng = np.random.default_rng(seed)
    # 逐展示打乱，记录与标签同步移动，不把展示内原有顺序交给学习器。
    perm = np.concatenate([a + rng.permutation(b-a) for a,b in zip(ptr,ptr[1:])])
    X = np.ascontiguousarray(fold.train[perm,:WIDTH])
    y = fold.y[perm].astype(np.int32)
    count = np.add.reduceat(y,ptr[:-1])
    assert np.array_equal(count,np.add.reduceat(fold.y,ptr[:-1],dtype=np.int64))
    assert (count>0).all() and (count<size).all() and size.sum()==len(y)
    if kind=="GBDT":
        weights = np.repeat(size.mean()/size, size)
        assert np.isclose(weights.mean(),1.) and np.allclose(np.add.reduceat(weights,ptr[:-1]),size.mean())
        return lgb.Dataset(X,label=y,weight=weights,feature_name=NAMES)
    return lgb.Dataset(X,label=y,group=size.astype(np.int32),feature_name=NAMES)


def fit_tree(fold, kind, leaves, rounds, seed=SEED):
    train = training_data(fold, kind, seed)
    model = lgb.train(options(kind,leaves),train,num_boost_round=rounds)
    assert model.feature_name()==NAMES and model.num_trees()==rounds
    return model


def score(fold, model, rounds):
    raw = model.predict(np.ascontiguousarray(fold.test[:,:WIDTH]),num_iteration=rounds,
                        raw_score=True,num_threads=THREADS)
    assert np.isfinite(raw).all() and len(raw)==fold.pt[-1]
    return raw,tie_ranks(fold,raw)


def m2(fold):
    raw,_ = fold.model("T","separate",.01)
    return raw,tie_ranks(fold,raw)


def main():
    start = perf_counter()
    rows,*aux = get_rows(DATES)
    old = read_json("selection.json")
    assert old["sample"]==digest(rows)
    best = old["selected"]
    assert (best["block"],best["loss"],best["penalty"])==("T","separate",.01)
    text_rule = read_json("tie_validation.json")
    assert text_rule["use_fallback"] and lgb.__version__=="4.6.0"
    features = matrix(rows,*aux)
    stats = {}
    results = []
    for day in DATES[-2:]:
        f = Fold(rows,features,day,make_pairs=False)
        raw,final = m2(f)
        base = per_list(f.yt,raw,f.pt)[:,0].mean()
        ref = per_list(f.yt,final,f.pt).mean(axis=0)
        adjustment = text_rule["validation"][day]
        assert abs(base-best["ndcg5_"+day[-2:]])<1.e-11
        assert abs(ref[0]-base-adjustment["gap"]*adjustment["n"]/len(f.users))<1.e-11
        stats[day]=dict(fit=f.i,valid=len(f.users),M2=ref.tolist())
        for kind in MODELS:
            for cap in LEAVES:
                model=fit_tree(f,kind,cap,max(STEPS))
                for step in STEPS:
                    raw,final=score(f,model,step)
                    values=per_list(f.yt,final,f.pt).mean(axis=0)
                    results.append(dict(date=day,model=kind,leaves=cap,trees=step,
                                        **dict(zip(METRICS,values.tolist()))))
                print(day,kind,cap,round(perf_counter()-start,1),"seconds",flush=True)
    grid=[]
    for kind in MODELS:
        for cap in LEAVES:
            for num in STEPS:
                daily=[r['ndcg5'] for r in results if (r['model'],r['leaves'],r['trees'])==(kind,cap,num)]
                assert len(daily)==2
                grid.append(dict(model=kind,leaves=cap,trees=num,ndcg5_11=daily[0],
                                 ndcg5_12=daily[1],mean=sum(daily)/2))
    chosen={k:min((t for t in grid if t["model"]==k),
                  key=lambda t:(-t["mean"],t["leaves"],t["trees"])) for k in MODELS}
    for fname,data in [("tree_screen.csv",grid),("tree_folds.csv",results)]:
        with (HERE/fname).open("w",encoding="utf-8-sig",newline="") as h:
            writer=csv.DictWriter(h,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    record=dict(version=lgb.__version__,plan=plan_hash(),sample=old["sample"],features=NAMES,
                folds=stats,selected=chosen,metric_order=METRICS,grid=grid,
                options={k:options(k,chosen[k]["leaves"]) for k in MODELS})
    (HERE/"tree_selection.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf8")
    print("M2",stats,"selected",chosen,flush=True)


if __name__=="__main__":
    main()
