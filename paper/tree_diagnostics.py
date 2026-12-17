"""按新闻是否曾曝光，直接从正例名次分解完整列表的前五位得分。"""
import json
from pathlib import Path
import numpy as np
from rank_metrics import paired_ci

HERE = Path(__file__).resolve().parent


def audit(pred, y, cold, ptr):
    # 逐正例数排在前面的候选和得分并列者。并列区间跨过第 5 名时只计入相应份额。
    discount = 1 / np.log2(np.arange(2,7))
    n = len(ptr)-1
    parts, auc = np.zeros((n,4)), np.full((n,3),np.nan)
    tied = 0
    for i, (a,b) in enumerate(zip(ptr,ptr[1:])):
        s, label, new = pred[a:b], y[a:b], cold[a:b]
        ideal = discount[:label.sum()].sum()
        if len(s)>5:
            order = np.sort(s)[::-1]
            tied += int(order[4] == order[5])
        for pos in np.flatnonzero(label):
            left, width = (s>s[pos]).sum(), (s==s[pos]).sum()
            j = 0 if new[pos] else 1
            parts[i,j] += discount[left:left+width].sum() / (width*ideal)
            parts[i,j+2] += max(0,min(5-left,width))/width
        for j, mask in enumerate((new,~new,np.ones_like(new))):
            diff = s[mask & label][:, None] - s[mask & ~label]
            if diff.size:
                auc[i,j] = ((diff>0).sum()+.5*(diff==0).sum())/diff.size
    return parts,auc,tied


def main():
    s = json.loads((HERE/"tree_results.json").read_text(encoding="utf8"))
    data = np.load(HERE/"tree_13.npz",allow_pickle=False)
    y, users, cold, ptr = (data[k] for k in ("labels","users","cold","ptr"))
    groups = ("cold","warm")
    result = dict(columns=["cold_ndcg5","warm_ndcg5","cold_hits5","warm_hits5"],
                  within_auc_columns=groups)
    ref, prev = None,None
    for k in ("M2","GBDT","LambdaMART"):
        parts, auc, tied = audit(data[k],y,cold,ptr)
        avg = parts.mean(0)
        a = np.nanmean(auc,axis=0)
        np.testing.assert_allclose([avg[0],avg[1],sum(avg[2:])],s["contributions"][k],rtol=0,atol=1e-11)
        np.testing.assert_allclose([sum(avg[:2]),a[2]],s["metrics"][k][:2],rtol=0,atol=1e-11)
        for j,g in enumerate(groups):
            assert abs(a[j]-s["within"][g]["auc"][k])<1e-11
            assert np.isfinite(auc[:,j]).sum()==s["within"][g]["n"]
        out = dict(mean=avg.tolist(),ties_at_5=tied)
        if k=="M2":
            ref,prev = parts,auc
        else:
            out["gap"] = (parts-ref).mean(0).tolist()
            out["ci"] = paired_ci(parts-ref,users).tolist()
            out["auc_gap"] = np.nanmean(auc[:,:2]-prev[:,:2],axis=0).tolist()
            out["auc_ci"] = paired_ci(np.column_stack((auc[:,:2]-prev[:,:2],parts[:,:2]-ref[:,:2])),
                                      users)[:,:2].tolist()
        result[k]=out
        print(k,out,flush=True)
    (HERE/"tree_diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    main()
