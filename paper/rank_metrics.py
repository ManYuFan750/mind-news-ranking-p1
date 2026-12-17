"""按展示计算 MIND 排序指标，按读者对模型差值做配对重抽样。"""
import numpy as np

METRICS = ("ndcg5", "auc", "mrr", "ndcg10")


def _ratio(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def per_list(y, score, indptr):
    """输入为按展示连续排列的二元标签、分数和起止偏移。每行按 METRICS 排列。

    并列名次取均匀随机打破并列的期望。全正时 AUC 未定义，无正例时
    全部指标未定义，均记为 NaN。汇总时按列使用 np.nanmean。
    """
    y, score, ptr = np.asarray(y), np.asarray(score, float), np.asarray(indptr)
    if (y.ndim != 1 or score.shape != y.shape or not np.isfinite(score).all()
            or not ((y == 0) | (y == 1)).all()):
        raise ValueError("标签必须为 0/1，分数须为等长且有限的一维数组")
    if (ptr.ndim != 1 or not ptr.size or ptr.dtype.kind not in "iu"
            or ptr[0] != 0 or ptr[-1] != len(y) or np.any(ptr[1:] <= ptr[:-1])):
        raise ValueError("indptr 须从 0 严格递增至候选总数")
    if not len(y):
        return np.empty((0, len(METRICS)))
    ptr = ptr.astype(np.intp, copy=False)
    start, size = ptr[:-1], np.diff(ptr)
    # 每篇新闻只参与所在展示的排序。相邻展示的同分项也要分开。
    order = np.concatenate([a + np.argsort(score[a:b])[::-1]
                            for a, b in zip(start, ptr[1:])])
    scores = score[order]
    boundary = np.r_[True, scores[1:] != scores[:-1]]
    boundary[start] = True
    blocks = np.flatnonzero(boundary)
    width = np.diff(np.r_[blocks, len(y)])
    # 同分块内每个位置被点击的概率等于该块中正例的占比。
    hits = np.add.reduceat(y[order], blocks, dtype=np.int64)
    prob = np.repeat(hits / width, width)
    pos = np.add.reduceat(y, start, dtype=np.int64)
    rank = np.arange(1, len(y) + 1) - np.repeat(start, size)

    # 同分块中取平均名次。正例名次之和减去理想名次之和即逆序对数，
    # 并列算半对。用两倍名次做整数运算，全同分时 AUC 精确等于 0.5。
    rank2 = 2 * rank[blocks] + width - 1
    first = np.searchsorted(blocks, start)
    inversions2 = np.add.reduceat(rank2 * hits, first) - pos * (pos + 1)
    auc = 1 - _ratio(inversions2, 2 * pos * (size - pos))
    mrr = _ratio(np.add.reduceat(prob / rank, start), pos)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0., discount.cumsum()]

    def ndcg(k):
        weights = np.r_[0., discount[:k], 0.]
        dcg = np.add.reduceat(prob * weights[np.minimum(rank, k + 1)], start)
        return _ratio(dcg, ideal[np.minimum(pos, k)])

    return np.column_stack((ndcg(5), auc, mrr, ndcg(10)))


def paired_ci(deltas, users, seed=20261217, reps=2000):
    """按读者有放回抽样，保留该读者的全部展示。返回各列的 95% 百分位区间。"""
    d, u = np.asarray(deltas, float), np.asarray(users)
    if (u.ndim != 1 or not len(u) or d.shape != (len(u), len(METRICS))
            or np.isinf(d).any() or reps <= 0):
        raise ValueError("每次展示对应一个读者编号和四个指标差值，重抽样次数须为正")
    ids, group = np.unique(u, return_inverse=True)
    # 对每个指标分别累计有效展示数，重抽后再除，保持展示等权。
    sums = np.zeros((len(ids), d.shape[1]))
    counts = np.zeros_like(sums)
    np.add.at(sums, group, np.nan_to_num(d))
    np.add.at(counts, group, ~np.isnan(d))
    rng = np.random.default_rng(seed)
    means = np.empty((reps, d.shape[1]))
    for i in range(0, reps, 64):
        draw = rng.integers(len(ids), size=(min(64, reps - i), len(ids)))
        means[i:i + 64] = _ratio(sums[draw].sum(1), counts[draw].sum(1))
    ci = np.full((2, d.shape[1]), np.nan)
    valid = np.isfinite(means).any(axis=0)
    ci[:, valid] = np.nanpercentile(means[:, valid], [2.5, 97.5], axis=0)
    return ci
