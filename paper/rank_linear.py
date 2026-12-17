"""完整候选集排序。12 日选 M0 的惩罚强度，13 日比较；固定惩罚另作逐日检查。"""
import json
import csv
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from rank_data import data, split, features, DAYS, HERE, FEATURES
from rank_metrics import per_list, paired_ci, METRICS

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
CHECK = 0.01


def contrasts(x, y, ptr):
    """训练展示等权，每个正负对的权重为 1 / (展示数 * 该展示配对数)。"""
    counts = np.add.reduceat(y, ptr[:-1], dtype=np.int64)
    pairs = counts * (np.diff(ptr) - counts)
    assert (pairs > 0).all()
    z = np.empty((pairs.sum(),x.shape[1]))
    offset = 0
    for a,b,n in zip(ptr,ptr[1:],pairs):
        rows = x[a:b]
        z[offset:offset+n] = (rows[y[a:b], None] - rows[~y[a:b]]).reshape(n,-1)
        offset += n
    w = np.repeat(1./(len(pairs)*pairs), pairs)
    assert np.isclose(w.sum(), 1.)
    return z,w


def fit(z, w, penalty):
    def objective(beta):
        margin = z @ beta
        value = w @ np.logaddexp(0., -margin) + penalty * (beta @ beta) / 2
        gradient = penalty*beta - z.T @ (w * expit(-margin))
        return value,gradient
    res = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True,
                   options={"gtol":1e-9, "ftol":1e-13, "maxiter":250})
    assert res.success and abs(res.jac).max() < 1e-6, res
    return res.x


def metrics(y, ptr, predictions):
    return {k:per_list(y, v, ptr) for k,v in predictions.items()}


def main():
    rows, news, lookup, vec = data()
    X = features(rows, news, lookup, vec)
    y, ptr, users = split(rows)
    report = {"features":FEATURES, "selection":[], "rolling":[], "days":{},
              "numpy":np.__version__, "scipy":scipy.__version__}
    for day in DAYS[1:]:
        i = sum(r[2] < day for r in rows)
        j = sum(r[2] <= day for r in rows)
        a,b = ptr[i],ptr[j]
        mu = X[:a].mean(0)
        sd = X[:a].std(0)
        # 只有首日用于拟合时，热度与曝光次数均为常数，其系数自动为 0。
        sd[sd < 1e-12] = 1.
        train, test = (X[:a]-mu)/sd, (X[a:b]-mu)/sd
        Z,w = contrasts(train,y[:a],ptr[:i+1])
        yt,pt,u = y[a:b],ptr[i:j+1]-a,users[i:j]
        assert pt[0] == 0 and pt[-1] == len(yt)
        print(day,"train",i,"pairs",len(w),"evaluate",len(pt)-1,flush=True)
        fitted = {}
        def linear(dim, penalty):
            if (dim,penalty) not in fitted:
                beta = fit(Z[:,:dim],w,penalty)
                fitted[dim,penalty] = (beta,(test[:,:dim]*beta).sum(1))
            return fitted[dim,penalty]
        # 每折固定 lambda = 0.01，用于检查方向，不参与参数选择。
        rolling = metrics(yt,pt,{"M0":linear(4,CHECK)[1], "M1":linear(5,CHECK)[1]})
        diff = rolling["M1"] - rolling["M0"]
        roll = dict(day=day, fit=i, n=j-i, penalty=CHECK,
                    M0=rolling["M0"][:,0].mean(), M1=rolling["M1"][:,0].mean(),
                    gap=diff[:,0].mean(), ci=paired_ci(diff,u)[:,0].tolist())
        report["rolling"].append(roll)
        print("check",roll,flush=True)
        if day == DAYS[-2]:
            for penalty in PENALTIES:
                v = per_list(yt,linear(4,penalty)[1],pt)
                report["selection"].append({"lambda":penalty, "ndcg5":v[:,0].mean()})
            chosen = max(report["selection"], key=lambda r:r["ndcg5"])["lambda"]
            report["chosen"] = chosen
        if day not in DAYS[-2:]:
            continue
        coef0,s0 = linear(4, chosen)
        coef1,s1 = linear(5, chosen)
        scores = dict(Random=np.zeros(len(yt)),Popularity=X[a:b,0],Cosine=X[a:b,4],M0=s0,M1=s1)
        v = metrics(yt,pt,scores)
        delta = v["M1"] - v["M0"]
        ci = paired_ci(delta,u)
        change = delta[:,0]
        history = np.array([len(r[3]) for r in rows[i:j]])
        # M0、M1 重新拟合共同系数。空历史时 M1 的语义项在展示内为常数。
        empty = np.repeat(history == 0,np.diff(pt))
        assert np.all(X[a:b][empty][:,[1,2,4]] == 0)
        assert np.isclose(v["Random"][:,1].mean(),0.5)
        mask = X[a:b,3]==0
        report["days"][day] = dict(n_train=i,n_pairs=len(w),n=j-i, users=len(np.unique(u)),
                empty=int((history==0).sum()),exposures=len(yt), clicks=int(yt.sum()),
                new_exposures=int(mask.sum()),new_clicks=int(yt[mask].sum()),
                center=mu.tolist(),scale=sd.tolist(),beta0=coef0.tolist(),beta1=coef1.tolist(),
                metrics={k:t.mean(0).tolist() for k,t in v.items()},
                delta=delta.mean(0).tolist(),ci=ci.tolist(),
                improve=int((change>1e-12).sum()),decline=int((change< -1e-12).sum()),
                same=int((abs(change)<=1e-12).sum()),
                gain_total=change[change>0].sum()/(j-i),loss_total=change[change<0].sum()/(j-i))
        print("metrics",report["days"][day],flush=True)
        # 排序结果按原日志顺序存储，不含 14 日及 E1、E2。
        np.savez_compressed(HERE/f"linear_{day[-2:]}.npz", **scores,
                            ptr=pt, ids=[r[0] for r in rows[i:j]], users=u, labels=yt,
                            is_new=mask, history=history)
    (HERE/"linear_results.json").write_text(json.dumps(report, indent=2),encoding="utf8")
    with (HERE/"rolling.csv").open("w",newline="",encoding="utf-8-sig") as f:
        out = csv.DictWriter(f,fieldnames=report["rolling"][0].keys())
        out.writeheader()
        out.writerows(report["rolling"])


if __name__ == "__main__":
    main()
