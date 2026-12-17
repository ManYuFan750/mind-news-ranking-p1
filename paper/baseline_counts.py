"""为选型备忘复核配对数量、采样与历史长度。只计算样本规模，不训练排序模型。"""
import json
import numpy as np
from describe import load,HERE

def main():
    rows,*_=load()
    size=np.array([len(c) for i,u,d,h,c,y in rows])
    clicked=np.array([int(y.sum()) for i,u,d,h,c,y in rows])
    length=np.array([len(h) for i,u,d,h,c,y in rows])
    neg=size-clicked
    pairs=clicked*neg
    top=round(len(rows)*0.01)
    assert np.all(neg>0) and np.all(clicked>0)
    out=dict(displays=len(rows),pairs=int(pairs.sum()),median=float(np.median(pairs)),
             maximum=int(pairs.max()),largest_lists=top,
             largest_pairs=int(np.sort(pairs)[-top:].sum()),
             share_largest=float(np.sort(pairs)[-top:].sum()/pairs.sum()),
             fewer_than_4_neg=int((neg<4).sum()),history_over_50=int((length>50).sum()),
             maximum_history=int(length.max()))
    (HERE/'baseline_counts.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(out)

if __name__=='__main__':
    main()
