"""对前五位增量作加法分解。按新闻有无更早曝光拆开分子，保留整张列表的理想 DCG。"""
import json

import numpy as np
from rank_metrics import per_list, paired_ci
from rank_data import HERE, DAYS
from figures import frame, export, YELLOW, RED, INK, cn


def contributions(scores, labels, new, ptr):
    """三列依次是此前零曝光、此前有曝光的 nDCG@5 贡献，以及前五位中的正例篇数。"""
    discount = 1 / np.log2(np.arange(2,7))
    out = np.zeros((len(ptr)-1,3))
    for i,(a,b) in enumerate(zip(ptr,ptr[1:])):
        y = labels[a:b]
        s = scores[a:b]
        cold = new[a:b]
        ideal = discount[:y.sum()].sum()
        # 每个正例可能处在并列区间的任一位置。
        for val, is_new in zip(s[y],cold[y]):
            left = (s>val).sum()
            width = (s==val).sum()
            out[i,0 if is_new else 1] += discount[left:left+width].sum()/width/ideal
            out[i,2] += max(0,min(5-left,width))/width
    assert np.allclose(out[:,:2].sum(1),per_list(labels,scores,ptr)[:,0],atol=1e-12,rtol=0)
    return out


def evidence(day):
    r = np.load(HERE/f"linear_{day[-2:]}.npz",allow_pickle=False)
    labels, new, ptr, users = (r[k] for k in ("labels","is_new","ptr","users"))
    a,b = (contributions(r[k],labels,new,ptr) for k in ["M0","M1"])
    d = b-a
    di = np.column_stack([d,d[:,0]+d[:,1]])
    ci = paired_ci(di,users)
    return dict(columns=["first_in_dev","previously_exposed","expected_clicks_in_top5","ndcg5"],
                M0=a.mean(0).tolist(), M1=b.mean(0).tolist(), delta=di.mean(0).tolist(),
                ci=ci.tolist(), counts_change=[int((d[:,2]>1.e-12).sum()),
                    int((d[:,2]< -1.e-12).sum()),int((abs(d[:,2])<=1.e-12).sum())])


def plot(roll):
    fig,ax=frame(2.16,'nDCG@5 增量')
    ax.set_position([.151,.18,.833,.783])
    x=np.arange(4)
    y=np.array([r['gap'] for r in roll])
    lower,upper=np.array([r['ci'] for r in roll]).T
    ax.set_yticks(np.arange(0,.065,.01),[f'{j:.2f}' for j in np.arange(0,.065,.01)])
    ax.set_ylim(0,.060)
    ax.set_xlim(-.51,3.51)
    ax.grid(axis='y',ls='--',color='#D4D4D4',lw=.68)
    ax.bar(x,y,width=.51,color=YELLOW,edgecolor=INK,linewidth=.75)
    ax.errorbar(x,y,yerr=[y-lower,upper-y],fmt='o',ms=4,capsize=4,
                capthick=1.25,color=RED,lw=1.35)
    ax.set_xticks(x,[f"11 月 {d} 日" for d in range(10,14)],fontproperties=cn(10,True))
    for i,value in enumerate(y):
        ax.text(i,.006,f'{value:+.4f}',ha="center",va="center",fontsize=9.7)
    export(fig,ax,"daily_lift")


if __name__=='__main__':
    linear = json.loads((HERE/"linear_results.json").read_text(encoding="utf8"))
    out = {day:evidence(day) for day in DAYS[-2:]}
    for day,v in out.items():
        assert np.isclose(v["delta"][-1],linear["days"][day]["delta"][0])
        print(day,v)
    (HERE/"rank_evidence.json").write_text(json.dumps(out,indent=2), encoding="utf8")
    plot(linear["rolling"])
