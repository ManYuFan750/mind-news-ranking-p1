"""小样本验算与完整样本的时间边界断言。"""
import numpy as np
from scipy.optimize import check_grad
from scipy.special import logsumexp
from heat_models import matrix, loss_function, get_rows, DATES


def check_objectives():
    x=np.array([[1.,-.5],[2.,.5],[-1.,1],[.1,-.3],[2.,1.5],[.5,1.2],[-3.,1.]])
    y=np.array([1,0,0,1,0,1,0],dtype=bool)
    ptr=np.array([0,3,7])
    w=np.array([.35,-.6])
    scores=x@w
    for obj in ("list","separate"):
        f=loss_function(x,y,ptr,obj)
        values=[]
        for lo,hi in zip(ptr[:-1],ptr[1:]):
            a,b=scores[lo:hi],y[lo:hi]
            values.append(np.mean([logsumexp(a if obj=="list" else np.r_[a[~b],t])-t for t in a[b]]))
        np.testing.assert_allclose(f(w)[0],np.mean(values),rtol=1e-12)
        assert check_grad(lambda v:f(v)[0],lambda v:f(v)[1],w)<2.e-6
        shifted=x.copy()
        shifted[3:]+=100
        np.testing.assert_allclose(loss_function(shifted,y,ptr,obj)(w)[1],f(w)[1],atol=1e-10)


def main():
    check_objectives()
    rows,*params=get_rows(DATES)
    x=matrix(rows,*params)
    short=[r for r in rows if r[2]<=DATES[-2]]
    last=[(*r[:5],~r[5] if r[2]==DATES[-1] else r[5]) for r in rows]
    other=matrix(last,*params)
    np.testing.assert_array_equal(x,other)
    prefix=matrix(short,*params)
    np.testing.assert_array_equal(prefix,x[:len(prefix)])
    # 核对 11 日第一张列表中出现过的候选，手算前两天的计数。
    sample=next(r[4] for r in rows if r[2]==DATES[2] and len(r[4])>=20)
    article_set=set(sample)
    exposure={j:np.zeros(3) for j in sample}
    for _,_,d,_,c,y in rows:
        if d>=DATES[2]:
            break
        for j,v in zip(c,y):
            if j in article_set:
                exposure[j]+=(1. if d==DATES[1] else .5)*np.array([1,v,y.mean()])
    keys=[j for r in rows if r[2]==DATES[2] for j in r[4]]
    base=sum(len(r[4]) for r in rows if r[2]<DATES[2])
    for j,(n,k,e) in exposure.items():
        obs=x[base+keys.index(j)]
        np.testing.assert_allclose(obs[5:8],[np.log((1+k)/(1+e)),np.log1p(n),float(n==0)],atol=1e-12)
    print("OK: losses, gradients, offsets, 12th label flip, future truncation, discounted counts")


if __name__=="__main__":
    main()
