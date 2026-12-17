"""重算 development 前四日的描述统计与组内比较。全程不训练排序模型。"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, *HERE.parents) if (p / "data/sample_split.csv").is_file()), HERE)
DATA = ROOT / "data"
DATES = ("2019-11-09", "2019-11-10", "2019-11-11", "2019-11-12")
LABELS = {"news": "新闻", "sports": "体育", "finance": "财经",
          "lifestyle": "生活方式", "entertainment": "娱乐"}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(dates=DATES):
    """默认读前四日，排序实验可显式加入 13 日。14 日不解析候选和标签。"""
    if not set(dates).issubset((*DATES, "2019-11-13")):
        raise ValueError("超出 Problem 1 开发范围")
    meta = json.loads((DATA / "embedding_metadata.json").read_text("utf-8-sig"))
    for file, digest in meta["sha256"].items():
        assert sha256(DATA / file) == digest, file
    with (DATA / "sample_split.csv").open(encoding="utf-8-sig", newline="") as f:
        wanted = [r["impression_id"] for r in csv.DictReader(f)
                  if (r["source"], r["split"]) == ("train", "development")]
    ids = set(wanted)
    assert len(ids) == len(wanted)
    with (DATA / "news_embedding_index.tsv").open(encoding="utf-8-sig", newline="") as f:
        lookup = {r["news_id"]: int(r["row"]) for r in csv.DictReader(f, delimiter="\t")}
    vec = np.load(DATA / "news_embedding.npy", mmap_mode="r", allow_pickle=False)
    assert vec.shape == (len(lookup), 384) and meta["dimension"] == 384
    with ZipFile(ROOT / "MINDsmall_train.zip") as z:
        raw = z.read("news.tsv")
        assert hashlib.sha256(raw).hexdigest() == meta["source_news_sha256"]["train"]
        news = {v[0]: v[1:5] for v in (s.split("\t") for s in raw.decode().splitlines())}
        records, seen, date_counts = [], set(), Counter()
        with z.open("behaviors.tsv") as f:
            for line in f:
                iid, uid, stamp, rest = line.split(b"\t", 3)
                iid = iid.decode()
                if iid not in ids:
                    continue
                assert iid not in seen
                seen.add(iid)
                day = datetime.strptime(stamp.decode().split()[0], "%m/%d/%Y").date().isoformat()
                date_counts[day] += 1
                if day not in dates:  # 留出日期只核对编号和日期，不拆解点击标签。
                    continue
                hist, items = rest.decode().rstrip("\r\n").split("\t")
                pairs = [v.rsplit("-", 1) for v in items.split()]
                assert {a for _, a in pairs} == {"0", "1"}
                records.append((iid, uid.decode(), day, hist.split(),
                                [x for x, _ in pairs], np.array([a == "1" for _, a in pairs])))
        assert ids == seen
    return records, dict(sorted(date_counts.items())), news, lookup, vec


def ratio(n, clicks):
    return dict(shown=int(n), clicked=int(clicks), ctr=float(clicks / n))


def compare_groups(groups):
    """每个可比组一条记录。先在组内分别取平均，再对组等权。"""
    a, b = np.array([(r[1], r[2]) for r in groups], dtype=np.float64).T
    delta = a - b
    return dict(n=len(groups), clicked=float(a.mean()), unclicked=float(b.mean()),
                gap=float(delta.mean()), positive=int((delta > 0).sum()),
                share_positive=float((delta > 0).mean()))


def same_story(groups, single_only):
    """每个（新闻、日期）内只给每位读者一票，主分析限定该文当日只向其曝光一次。"""
    result = []
    included = 0
    both = 0
    for (article, day), readers in groups.items():
        yes, no = [], []
        for count, clicked, score in readers.values():
            if single_only and count != 1:
                continue
            (yes if clicked else no).append(score)
        included += len(yes) + len(no)
        if yes and no:
            both += len(yes) + len(no)
            result.append((day, float(np.mean(yes)), float(np.mean(no))))
    return result, dict(eligible_reader_article_days=included, comparable_reader_article_days=both)


def summarize_sample():
    rows, days, news, index, mat = load()
    histories = {}
    presentations, readers = Counter(), Counter()
    # 每个大类按全部、历史未见、历史已见三个口径计数。空历史只进入全部。
    def empty_table():
        return np.zeros((3, 2), dtype=np.int64)

    by_category = defaultdict(empty_table)
    sizes, clicks, s1, s0, matched = [], [], [], [], []
    all_groups, restricted, paired = [], [], []
    # 单篇新闻同日可能向同一人曝光多次。保留次数以区分主分析和重复曝光核查。
    stories = defaultdict(dict)
    used_news = set()
    values, labels, seen, per_day = [], [], [], []
    empty, changed = 0, 0
    for _, u, day, hist, cand, y in rows:
        assert y.any() and (~y).any() and len(cand) == len(set(cand))
        assert histories.setdefault(u, hist) == hist
        readers[u] += 1
        used_news.update(cand)
        used_news.update(hist)
        sizes.append(len(cand))
        clicks.append(int(y.sum()))
        presentations.update(cand)
        keys = [tuple(news[j][:2]) for j in cand]
        known = {tuple(news[k][:2]) for k in hist}
        familiar = np.array([k in known for k in keys])
        for (cat, _), flag, clicked in zip(keys, familiar, y):
            a = by_category[cat]
            a[0, 0] += 1
            a[0, 1] += int(clicked)
            if hist:
                a[1 + int(flag), 0] += 1
                a[1 + int(flag), 1] += int(clicked)
        if not hist:
            empty += 1
            continue

        # 辅助核查：只用子类字符串、不匹配大类的候选数量。
        names = {b for _, b in known}
        changed += sum(b in names and (a,b) not in known for a,b in keys)
        h = mat[[index[k] for k in hist]].mean(axis=0, dtype=np.float64)
        v = mat[[index[k] for k in cand]].astype(np.float64)
        s = (v @ h) / (np.linalg.norm(h) * np.linalg.norm(v, axis=1))
        assert np.isfinite(s).all()
        values.append(s)
        labels.append(y)
        seen.append(familiar)
        per_day.append(np.full(len(s), DATES.index(day), dtype=np.int8))
        s1.append(s[y].mean())
        s0.append(s[~y].mean())
        all_groups.append((day, s1[-1], s0[-1]))
        for j, click, score in zip(cand, y, s):
            readers_today = stories[(j, day)]
            count, ever, prior = readers_today.get(u, (0, False, score))
            assert abs(prior - score) < 1e-9
            readers_today[u] = (count + 1, ever or bool(click), float(score))
        # 仅作描述：同一次展示内，配对大类及子类都相同的点击与未点击新闻。
        yes, no = defaultdict(list), defaultdict(list)
        for key, click, score in zip(keys,y,s):
            (yes if click else no)[key].append(score)
        matches = [(a,b) for k in sorted(yes.keys() & no.keys()) for a in yes[k] for b in no[k]]
        if matches:
            pair_pos, pair_neg = np.array(matches).mean(axis=0)
            restricted.append(all_groups[-1])
            paired.append((day, pair_pos, pair_neg))
            matched.append((len(matches),float(pair_pos-pair_neg)))

    val, event, flag, day_id = (np.concatenate(v) for v in (values, labels, seen, per_day))
    # 全体有历史曝光共享同一组边界。等于切点的观测进入较高组。
    cuts = np.quantile(val, [.25, .5, .75], method="linear")
    group = np.searchsorted(cuts, val, side="right")
    def split(mask):
        def stats(keep):
            return ratio(keep.sum(), event[keep].sum())
        return dict(all=stats(mask), unseen=stats(mask & ~flag), seen=stats(mask & flag))

    quartiles = [split(group==j) for j in range(4)]
    valid = split(np.ones(len(val),dtype=bool))
    order = sorted(by_category, key=lambda c:-int(by_category[c][0,0]))
    by_category["rest"] = np.sum([by_category[k] for k in order[5:]],axis=0)
    by_category["total"] = np.sum([by_category[k] for k in order],axis=0)
    table = {}
    for k in order[:5] + ["rest","total"]:
        a = by_category[k]
        table[k] = dict(label={**LABELS,"rest":"其他类别","total":"全部类别"}[k],
                        all=ratio(*a[0]),unseen=ratio(*a[1]),seen=ratio(*a[2]))
    for name in ["seen","unseen"]:
        assert table["total"][name] == valid[name]
    for name in ["seen","unseen","all"]:
        for metric in ["shown","clicked"]:
            assert sum(q[name][metric] for q in quartiles)==valid[name][metric]
    assert table["total"]["all"] == ratio(sum(sizes),sum(clicks))
    assert len(val)==sum(len(c) for _,_,_,h,c,_ in rows if h)
    assert event.sum()==sum(y.sum() for _,_,_,h,_,y in rows if h)
    d = np.subtract(s1,s0)
    pair_n, pair_d = zip(*matched)
    singles, single_counts = same_story(stories, True)
    pooled, pooled_counts = same_story(stories, False)
    assert sum(c for people in stories.values() for c,_,_ in people.values()) == len(val)
    assert len(paired) == len(restricted) == len(pair_d)
    assert all(j in index for j in used_news)
    for ids in np.array_split([index[k] for k in sorted(used_news)], 16):
        assert np.allclose(np.linalg.norm(mat[ids].astype(float), axis=1), 1, atol=1e-5)
    designs = {'all': all_groups, 'comparable': restricted, 'matched': paired,
               'news_day': singles, 'news_day_including_repeats': pooled}
    comparisons = {key:compare_groups(gs) for key,gs in designs.items()}
    daily = {key:{day:compare_groups([g for g in gs if g[0]==day])
                  for day in DATES} for key,gs in designs.items()}
    assert abs(comparisons['matched']['gap'] - np.mean(pair_d)) < 1e-12
    assert abs(comparisons['all']['gap'] - d.mean()) < 1e-12
    out = dict(days=days, sample=len(rows), users=len(readers), articles=len(presentations),
               readers_with_history=sum(bool(h) for h in histories.values()),
               repeated_readers=sum(n>1 for n in readers.values()),
               exposures=sum(sizes), clicks=sum(clicks), click_rate=sum(clicks)/sum(sizes),
               one_exposure=sum(v==1 for v in presentations.values()),
               missing_abstract=sum(not news[k][3].strip() for k in presentations),
               multiclick=sum(k>1 for k in clicks), empty_histories=empty, compared=len(d),
               pos=np.mean(s1), neg=np.mean(s0), mean_gap=d.mean(), n_positive=int((d>0).sum()),
               fraction_positive=float((d>0).mean()), n_categories=len(order),
               matched=dict(impressions=len(pair_d), pairs=sum(pair_n), avg_gap=np.mean(pair_d)),
               comparisons=comparisons, by_day_comparisons=daily, used_vectors=len(used_news),
               coverage=len(val)/sum(sizes), news_days=len(stories),
               single_counts=single_counts, pooled_counts=pooled_counts,
               valid=valid, by_category=table, name_only_reclassified=changed,
               cuts=cuts.tolist(), quartiles=quartiles,
               by_day={k:split(day_id==j) for j,k in enumerate(DATES)})
    fields = {"每次展示的候选新闻数（篇）":sizes, "每次展示的点击数（篇）":clicks,
              "每位读者的展示次数（次）":list(readers.values()),
              "每位读者的历史长度（条）":[len(h) for h in histories.values()],
              "每篇新闻的曝光次数（次）":list(presentations.values())}
    out["descriptive"] = {k:[len(x),float(np.mean(x)),float(np.std(x,ddof=1)),
                              *np.quantile(x,[.25,.5,.75]).tolist()] for k,x in fields.items()}
    return out


def write_tables(d):
    def write(name,lines):
        (HERE/name).write_text("\n".join(lines)+"\n",encoding="utf-8")
    lines = []
    for label,(n,mu,sd,q1,q2,q3) in d["descriptive"].items():
        lines.append(f"{label} & {n:,} & {mu:.2f} & {sd:.2f} & {q1:.0f} & {q2:.0f} & {q3:.0f}"+r" \\")
    write("sample.tex",lines)
    lines = []
    for k,v in d["by_category"].items():
        if k=="total":
            lines.append(r"\midrule")
        a=v["all"]
        row = [v["label"],f"{a['shown']:,}",f"{100*a['shown']/d['exposures']:.2f}",
               f"{a['clicked']:,}",f"{a['ctr']*100:.2f}",f"{v['seen']['shown']:,}",f"{v['unseen']['shown']:,}"]
        if k=="total":
            row=[r"\textbf{"+part+"}" for part in row]
        lines.append(" & ".join(row)+r" \\")
    write("categories.tex", lines)
    lines = []
    for i,row in enumerate(d["quartiles"]):
        v=row["all"]
        parts=[f"Q{i+1}",f"{v['shown']:,}",f"{v['clicked']:,}",f"{v['ctr']*100:.2f}",
               f"{row['seen']['shown']:,}",f"{row['unseen']['shown']:,}",
               f"{100*row['seen']['shown']/v['shown']:.2f}"]
        lines.append(" & ".join(parts)+r" \\")
    write("rates.tex",lines)
    designs = {'all':'全部有历史的展示', 'comparable':'可配对展示，全部候选',
               'matched':'可配对展示，同子类配对', 'news_day':'同篇新闻、同日，不同读者',
               'news_day_including_repeats':'同篇新闻同日，含重复曝光读者'}
    lines = []
    with (HERE/'comparisons.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['比较方式','日期','组数','已点击均值','未点击均值','均值差','差值为正的组数','正差占比(%)'])
        for key,label in designs.items():
            x = d['comparisons'][key]
            for day,xday in [('合计',x), *d['by_day_comparisons'][key].items()]:
                w.writerow([label,day,xday['n'],xday['clicked'],xday['unclicked'],
                            xday['gap'],xday['positive'],100*xday['share_positive']])
            if key != 'news_day_including_repeats':
                parts = [label,f"{x['n']:,}",f"{x['clicked']:.4f}",f"{x['unclicked']:.4f}",
                         f"{x['gap']:.4f}",f"{100*x['share_positive']:.1f}"]
                lines.append(" & ".join(parts)+r" \\")
    write('comparisons.tex',lines)
    with (HERE / "plot_data.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w=csv.writer(file)
        w.writerow(["分组依据","分组","子类历史","曝光次数","点击次数","点击率(%)"])
        for dim,records in [("大类",[(v["label"],v) for v in d["by_category"].values()]),
                            ("语义相似度",[(f"Q{i+1}",v) for i,v in enumerate(d["quartiles"])]),
                            ("日期",list(d["by_day"].items()))]:
            for name,v in records:
                for group,label in [("all","全部"),("seen","已见"),("unseen","未见")]:
                    x=v[group]
                    w.writerow([dim,name,label,x["shown"],x["clicked"],f"{100*x['ctr']:.6f}"])


if __name__ == "__main__":
    d=summarize_sample()
    write_tables(d)
    (HERE/"summary.json").write_text(json.dumps(d, ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print({k:d[k] for k in ('sample','exposures','clicks','used_vectors','coverage','single_counts',
                            'pooled_counts','news_days','comparisons')})
