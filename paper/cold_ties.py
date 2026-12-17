"""额外诊断：36 组筛选后，仅检验在空历史且冷新闻同分时的二级排序。"""
import json
import numpy as np
from heat_models import DATES,HERE,Fold,get_rows,matrix
from rank_metrics import per_list


def selected(config):
    return (config['block'],config['loss'],config['penalty'])


def tie_ranks(fold,score):
    """仅当零曝光组整组同分且与已曝光新闻没有并列时用首日预测辅助排序。"""
    result=score.copy()
    for i,r in enumerate(fold.target):
        if r[3]:
            continue
        a,b=fold.pt[i:i+2]
        part=score[a:b]
        cold=fold.raw[a:b,7]==1
        if cold.sum() < 2 or np.ptp(part[cold])>0 or (part[~cold]==part[cold][0]).any():
            continue
        aux=fold.raw[a:b,8]
        order=np.lexsort((aux,part))
        change=(np.diff(part[order])!=0)|(np.diff(aux[order])!=0)
        result[a+order]=np.r_[0,change.cumsum()]
    return result


def main():
    best=json.loads((HERE/'selection.json').read_text())['selected']
    rows,*aux=get_rows(DATES)
    x=matrix(rows,*aux)
    report={}
    for day in DATES[-2:]:
        f=Fold(rows,x,day,make_pairs=best["loss"]=="pair")
        s,_=f.model(*selected(best))
        improved=tie_ranks(f,s)
        empty=np.array([not r[3] for r in f.target])
        a,b=(per_list(f.yt,v,f.pt) for v in [s,improved])
        assert np.array_equal(a[~empty],b[~empty])
        assert abs(a[:,0].mean()-best["ndcg5_"+day[-2:]])<1.e-10
        d=(b[:,0]-a[:,0])[empty]
        report[day]=dict(n=int(empty.sum()),before=a[empty,0].mean(),after=b[empty,0].mean(),
                         gap=d.mean(),improved=int((d>1e-12).sum()),worse=int((d< -1e-12).sum()))
    # 仅两个验证日空历史组的 nDCG@5 均提高才启用，以防小样本偶然波动。
    use=all(t['gap']>0 for t in report.values())
    log=dict(validation=report,use_fallback=use)
    (HERE/'tie_validation.json').write_text(json.dumps(log,indent=2),encoding='utf8')
    print(log)


if __name__=='__main__':
    main()
