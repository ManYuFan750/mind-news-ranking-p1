"""只做描述性比较。按原始日志的展示时间和课程指定开发样本筛选，不读取留出点击。"""
from collections import Counter, defaultdict
import json, csv
from zipfile import ZipFile
import numpy as np
from describe import ROOT,HERE,DATES,load


def load_entity_sets():
    with ZipFile(ROOT / 'MINDsmall_train.zip') as z, z.open('news.tsv') as f:
        result = {}
        for line in f:
            row = line.decode('utf8').rstrip('\r\n').split('\t')
            result[row[0]] = {x['WikidataId'] for field in row[6:8] for x in json.loads(field or '[]') if x.get('WikidataId')}
        return result


def build():
    """建立混合展示和同子类新闻对，保留点击方向及实体标注条件。"""
    rows,_,news,index,mat = load()
    ent = load_entity_sets()
    cats = {key:tuple(val[:2]) for key,val in news.items()}
    # 读者、日期、文章的展示编号集合，用于辨认当天反复共同出现的新闻对。
    positions = defaultdict(set)
    exposures = Counter()
    for iid,u,day,h,cand,y in rows:
        exposures.update(cand)
        if h:
            for k in cand:
                positions[u,day,k].add(iid)
    # 每条记录依次存：组键、展示、读者、是否点击左文、两篇相似度、共同出现唯一、
    # 两候选及历史有标注、无共享且有标注、每条历史均有标注。
    samples = []
    dual = []
    for iid,u,day,h,cand,y in rows:
        if not h: continue
        hcats = {cats[j] for j in h}
        is_seen = np.array([cats[j] in hcats for j in cand],dtype=bool)
        n,k = len(cand),int(y.sum())
        if 0 < is_seen.sum() < n:
            dual.append((u,day,n,k,int(is_seen.sum()),int(y[is_seen].sum())))
        y1,y0=defaultdict(list),defaultdict(list)
        for j,is_clicked in zip(cand,y):
            (y1 if is_clicked else y0)[cats[j]].append(j)
        candidates=[(a,b) for key in sorted(y1.keys() & y0.keys()) for a in y1[key] for b in y0[key]]
        if not candidates: continue
        hvec=mat[[index[r] for r in h]].mean(axis=0,dtype='float64')
        hvec /= np.linalg.norm(hvec)
        related = set().union(*(ent[j] for j in h))
        annotated = all(ent[j] for j in h)
        for a,b in candidates:
            once = len(positions[u,day,a] & positions[u,day,b]) == 1
            left,right = sorted((a,b))
            side = int(a==left)
            x = mat[[index[left],index[right]]].astype(float)
            sa,sb=(x@hvec)/np.linalg.norm(x,axis=1)
            good = bool(related and ent[a] and ent[b])
            distinct = good and related.isdisjoint(ent[a]) and related.isdisjoint(ent[b])
            samples.append(((day,left,right),iid,u,side,float(sa),float(sb),once,good,distinct,annotated))
    return rows,exposures,dual,samples,ent


def balance(records,minimum=1):
    """按日期及无序新闻对分组，分别计算选 A 和选 B 的均值，再各给一半权重。"""
    pool=defaultdict(lambda:[[],[]])
    for rec in records:
        pool[rec[0]][rec[3]].append(rec)
    result = {}
    for key,(b,a) in pool.items():
        if min(len(a),len(b))<minimum: continue
        gap_a = float(np.mean([r[4]-r[5] for r in a]))
        gap_b = float(np.mean([r[5]-r[4] for r in b]))
        result[key]=((gap_a+gap_b)/2,a+b)
    return result


def summarize(groups):
    flat=[r for g,l in groups.values() for r in l]
    stats=np.asarray([g for g,l in groups.values()])
    return dict(n=len(stats),records=len(flat),users=len({r[2] for r in flat}),impressions=len({r[1] for r in flat}),
                news=len({j for r in flat for j in r[0][1:]}),pairs=len({r[0][1:] for r in flat}),pos=int((stats>0).sum()),
                avg=float(stats.mean()),median=float(np.median(stats)),q25=float(np.quantile(stats,.25)),q75=float(np.quantile(stats,.75)))


def list_stats(dual):
    obs=np.array([m/k for u,day,n,k,r,m in dual])
    eligible=np.array([r/n for u,day,n,k,r,m in dual])
    return dict(n=len(dual), users=len({r[0] for r in dual}),eligible=float(eligible.mean()),observed=float(obs.mean()),
                gap=float(np.mean(obs-eligible)),positive=int((obs>eligible).sum()),equal=int((abs(obs-eligible)<1e-10).sum()))


def export_tex(name, rows):
    lines = [' & '.join(row)+r" \\" for row in rows]
    (HERE/name).write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    rows,e,mixed,records,news_entities=build()
    once=[r for r in records if r[6]]
    subsets={
        'main': balance(once),
        'at_least_five':balance(once,minimum=5),
        'annotated':balance([r for r in once if r[7]]),
        'disjoint':balance([r for r in once if r[8]]),
        'complete':balance([r for r in once if r[8] and r[9]])}
    # 在相同新闻对和日期内改变可用读者限制，区分组集合改变与读者构成改变。
    for k in ('main','disjoint'):
        subsets[k+'_on_complete']={key:subsets[k][key] for key in subsets['complete']}
    names={'main':'两种选择均有读者','at_least_five':'每种选择至少五人',
           'annotated':'候选与历史有标注','disjoint':'与历史无已标注实体重合','complete':'无重合且历史逐篇有标注',
           'main_on_complete':'严格口径组内，全部可用读者','disjoint_on_complete':'严格口径组内，放宽历史标注要求'}
    details={}
    for k,g in subsets.items():
        details[k]={'all':summarize(g)}
        for day in DATES:
            details[k][day]=summarize({key:val for key,val in g.items() if key[0]==day})
        assert len(g)==sum(details[k][day]['n'] for day in DATES)
        for key,(d,items) in g.items():
            assert len(set(x[2] for x in items))==len(items)
            # 另一种计算式：两组读者的“左文减右文”均值之差的一半。
            c=[np.mean([r[4]-r[5] for r in items if r[3]==side]) for side in (1,0)]
            assert abs(d-(c[0]-c[1])/2)<1e-12
    same_day = len({r[0] for r in once})
    main=subsets['main']
    stats={'all':list_stats(mixed)}
    for day in DATES:
        stats[day]=list_stats([r for r in mixed if r[1]==day])
    # 仅用于描述不同权重的差异，不假设读者之间或同一新闻的曝光彼此独立。
    per_user=defaultdict(list)
    for u,day,n,k,r,m in mixed:
        per_user[u].append(m/k-r/n)
    by_reader=float(np.mean([np.mean(vals) for vals in per_user.values()]))
    # 逐次剔除同一篇新闻涉及的所有组。
    total=sum(v[0] for v in main.values())
    involvement=defaultdict(list)
    for (day,a,b),(g,_) in main.items():
        involvement[a].append(g)
        involvement[b].append(g)
    dropped=[(total-sum(v))/(len(main)-len(v)) for v in involvement.values()]
    eligible_names = {j for _,_,_,h,c,_ in rows for j in h+c}
    split=dict(raw_pairs=len(records), once=len(once), once_groups=same_day,
               once_articles=sum(k==1 for k in e.values()), single_share=sum(k==1 for k in e.values())/sum(e.values()),
               top93=sum(v for _,v in e.most_common(93)), total_exposures=sum(e.values()),
               no_ID=sum(not news_entities[j] for j in eligible_names), articles=len(eligible_names))
    report=dict(sample=split,mixed=stats,user_weighted_gap=by_reader,choices=details,
                omit_one_article=[min(dropped),max(dropped)])
    assert len(records)==48438 and len(once)==44962 and len(main)==3753
    (HERE/'paired_choice.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    with (HERE/'paired_choice.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['限制','日期','组数','配对记录数','读者数','展示数','不同新闻篇数','无序新闻对数','正差组数','均值','中位数','P25','P75'])
        for k in names:
            for date,r in details[k].items():
                w.writerow([names[k],date]+[r[field] for field in ('n','records','users','impressions','news','pairs','pos','avg','median','q25','q75')])
    with (HERE/'matched_groups.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['日期','候选A','候选B','选A人数','选B人数','选A组均值(A-B)','选B组均值(A-B)','组内对照差','无共享实体口径','逐篇均有标注且无重合口径'])
        for key,(gap,items) in sorted(main.items()):
            a=[r[4]-r[5] for r in items if r[3]]
            b=[r[4]-r[5] for r in items if not r[3]]
            w.writerow([*key,len(a),len(b),np.mean(a),np.mean(b),gap,
                        *[subsets[x].get(key,('',))[0] for x in ('disjoint','complete')]])
    export_tex('mixed.tex',[[('合计' if k=='all' else f"11 月 {int(k[-2:])} 日"),f"{stats[k]['n']:,}",
                            *[f'{stats[k][field]*100:.2f}' for field in ('eligible','observed','gap')]]
                            for k in (*DATES,'all')])
    export_tex('paired.tex',[[names[k],f"{a['n']:,}",f"{a['records']:,}",f"{a['avg']:.4f}",
                              f"{a['median']:.4f}",f"{100*a['pos']/a['n']:.1f}"]
                             for k in list(names)[:5] for a in [details[k]['all']]])
    print(split,by_reader,report['omit_one_article'])
    for k,r in details.items():
        print(k, r['all']['n'],round(r['all']['avg'],6),[round(r[d]['avg'],5) for d in DATES])


if __name__ == '__main__':
    main()
