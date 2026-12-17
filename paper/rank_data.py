"""共用的时间切分和特征。所有用于预测的累计量在当日结束后统一更新。"""
from collections import Counter
import numpy as np
from describe import DATES, HERE, load

DAYS = DATES + ("2019-11-13",)
FEATURES = ("popularity", "category_share", "subcategory_share", "log_exposure", "cosine")


def data():
    raw, counts, news, lookup, vec = load(DAYS)
    assert sum(counts.values()) == 31697
    rows = sorted(raw, key=lambda r: (r[2], int(r[0])))
    assert len(rows) == 19321 + 6327 and rows[19321][2] == DAYS[-1]
    return rows, news, lookup, vec


def split(rows):
    ptr = np.cumsum([0] + [len(r[4]) for r in rows])
    y = np.concatenate([r[5] for r in rows])
    users = np.array([r[1] for r in rows])
    return y, ptr, users


def features(rows, news, lookup, vec):
    """同大类、同子类占比的分母是给定历史篇数。新闻向量按编号映射。"""
    X = np.empty((sum(len(r[4]) for r in rows), len(FEATURES)), dtype=np.float64)
    cats = {j: (v[0], v[1]) for j, v in news.items()}
    exposure, clicks = Counter(), Counter()
    t = 0
    for day in DAYS:
        group = [r for r in rows if r[2] == day]
        p = clicks.total() / exposure.total() if exposure else 0.
        for _, _, _, h, c, y in group:
            part = X[t:t + len(c)]
            e = np.array([exposure[j] for j in c])
            part[:, 0] = (np.array([clicks[j] for j in c]) + 20*p)/(e+20)
            part[:, 3] = np.log1p(e)
            if h:
                broad = Counter(cats[j][0] for j in h)
                fine = Counter(cats[j] for j in h)
                part[:, 1] = [broad[cats[j][0]]/len(h) for j in c]
                part[:, 2] = [fine[cats[j]]/len(h) for j in c]
                avg = vec[[lookup[j] for j in h]].mean(axis=0, dtype=np.float64)
                part[:, 4] = vec[[lookup[j] for j in c]] @ (avg / np.linalg.norm(avg))
            else:
                part[:, [1, 2, 4]] = 0.
            t += len(c)
        for _, _, _, _, c, y in group:
            exposure.update(c)
            clicks.update(j for j, v in zip(c, y) if v)
    assert t == len(X) and np.isfinite(X).all()
    return X
