"""同一批曝光上的描述性对照。只读取 describe.load 返回的四天数据。"""
import csv
import json
from collections import defaultdict
import numpy as np

from describe import HERE, DATES, load


def main():
    s = json.loads((HERE/'summary.json').read_text(encoding='utf8'))
    records, _, news, lookup, mat = load()
    assert len(records) == s['sample']
    # 对每个有历史的读者只算一次归一化方向。给定历史在四天内恒定。
    used = {j for _,_,_,hist,_,_ in records for j in hist}
    vectors = {j:mat[lookup[j]].astype(np.float64) for j in used}
    means, unit, unique = {}, {}, {day:set() for day in DATES}
    for _,u,day,hist,_,_ in records:
        if hist:
            if u not in unit:
                means[u] = np.mean([vectors[j] for j in hist], axis=0)
                unit[u] = means[u] / np.linalg.norm(means[u])
            unique[day].add(u)
    sums = {day:np.sum([unit[u] for u in sorted(users)], axis=0) for day,users in unique.items()}
    design = {'all':[], 'common':[], 'within':[]}
    daily_mean = {day:np.mean([unit[u] for u in sorted(users)],axis=0) for day,users in unique.items()}
    for _,u,day,hist,candidates,votes in records:
        if not hist:
            continue
        v = mat[[lookup[j] for j in candidates]].astype(np.float64)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        # 先平均每位其他读者的余弦，故不再将其他读者的平均方向归一化。
        other = (sums[day]-unit[u]) / (len(unique[day])-1)
        scores = v @ np.column_stack((unit[u],other))
        delta = scores[votes].mean(axis=0)-scores[~votes].mean(axis=0)
        design['all'].append((u,day,*delta))
        buckets = defaultdict(lambda:[[],[]])
        for j,flag,score in zip(candidates,votes,scores):
            buckets[tuple(news[j][:2])][int(flag)].append(score)
        pairs = [a-b for neg,pos in buckets.values() for a in pos for b in neg]
        if pairs:
            design['common'].append((u,day,*delta))
            design['within'].append((u,day,*np.mean(pairs,axis=0)))
        # 所有展示均核查本人的余弦与同日均值的分解关系。
        assert np.allclose(scores[:,0], (v @ means[u])/np.linalg.norm(means[u]), atol=1e-12, rtol=0)
        n = len(unique[day])
        assert np.allclose((scores[:,0]+(n-1)*scores[:,1])/n, v @ daily_mean[day], atol=1e-12, rtol=0)

    def summarize(rows):
        own,others = np.array([x[2:] for x in rows]).T
        return dict(n=len(rows), users=len({x[0] for x in rows}), own=own.mean(),
                    other=others.mean(), difference=(own-others).mean(), positive=int((own>0).sum()),
                    negative=int((own<0).sum()), quantiles=np.quantile(own,[.1,.25,.5,.75,.9]).tolist())
    comparisons = {k:{'total':summarize(rows), **{day:summarize([x for x in rows if x[1]==day])
                   for day in DATES}} for k,rows in design.items()}
    for k,ref in zip(design,['all','comparable','matched']):
        a,b = comparisons[k]['total'],s['comparisons'][ref]
        assert a['n']==b['n'] and abs(a['own']-b['gap'])<1e-10 and a['positive']==b['positive']
    assert [r[:2] for r in design['common']]==[r[:2] for r in design['within']]

    # 直接标准化：固定全体有效曝光中已见子类所占的比例。
    p = s['valid']['seen']['shown']/s['valid']['all']['shown']
    adjusted = []
    for i,q in enumerate(s['quartiles'],1):
        w = q['seen']['shown']/q['all']['shown']
        rates = [q[name]['ctr'] for name in ('seen','unseen')]
        assert abs(w*rates[0]+(1-w)*rates[1]-q['all']['ctr']) < 1e-12
        adjusted.append(dict(group='Q'+str(i),n=q['all']['shown'],clicks=q['all']['clicked'],weight=w,
                             seen=rates[0],unseen=rates[1],raw=q['all']['ctr'],
                             fixed=p*rates[0]+(1-p)*rates[1]))
    out = dict(common_weight=p, rates=adjusted,
               unique_readers={k:len(v) for k,v in unique.items()}, comparisons=comparisons)
    (HERE/'history_check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (HERE/'history_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['比较范围','日期','展示数','读者数','本人历史差值','同日其他读者历史差值','差中之差','本人差值为正的展示数'])
        titles = ['全部有历史展示','可配对展示，全部候选','可配对展示，仅同子类']
        for name,groups in zip(titles,comparisons.values()):
            for date,r in groups.items():
                writer.writerow([name,date,r['n'],r['users'],r['own'],r['other'],r['difference'],r['positive']])
    with (HERE/'standardized.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['组别','曝光数','点击数','已见占比','已见点击率','未见点击率','原始点击率','统一已见占比后的点击率'])
        writer.writerows(r.values() for r in adjusted)
    lines = []
    for row in adjusted:
        labels = [row['group'],f"{row['n']:,}",f"{row['clicks']:,}"]
        labels += [f"{100*row[k]:.2f}" for k in ('weight','raw','fixed')]
        lines.append(' & '.join(labels)+r' \\')
    (HERE/'standardized.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    lines = []
    for name,k in zip(['全部有历史的展示','可配对展示，全部候选','可配对展示，仅同子类'],design):
        r = comparisons[k]['total']
        labels = [name,f"{r['n']:,}"]+[f"{r[x]:.4f}" for x in ('own','other','difference')]
        labels += [f"{100*r['positive']/r['n']:.1f}"]
        lines.append(' & '.join(labels)+r' \\')
    (HERE/'within.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Unique readers',out['unique_readers'])
    print('By day',[(day,round(r['difference'],5)) for day,r in comparisons['within'].items()])
    print('Same subcategory',comparisons['within']['total'])


if __name__ == '__main__':
    main()
