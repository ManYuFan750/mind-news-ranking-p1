"""跨日构造公共热度与零曝光文本预测。每次展示计一个训练单位。"""
import hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from describe import HERE, load, DATES
from rank_data import features, split, FEATURES
from rank_linear import contrasts, fit

BLOCK = {"B":5, "T":8, "C":9, "X":10}
COLUMNS = (*FEATURES, "recent_lift", "log_recent_exposure", "first_day",
           "first_day_text", "first_day_cosine")
LOSSES = ("pair", "list", "separate")
GRID = (1.e-4, 1.e-3, 1.e-2)


def get_rows(dates):
    rows, counts, news, index, vec = load(dates)
    rows.sort(key=lambda row: (row[2],int(row[0])))
    assert sum(counts.values()) == 31697 and len(rows) == sum(counts[d] for d in dates)
    return rows, news, index, vec


def digest(rows):
    h = hashlib.sha256()
    for iid, u, day, hist, cand, y in rows:
        h.update(('\t'.join((iid,u,day,' '.join(hist),' '.join(cand)))+'\n').encode())
        h.update(y.tobytes())
    return h.hexdigest()


def ridge_score(vectors, debut_n, debut_resid, wanted):
    """一篇旧文只贡献一行数据，截距不惩罚。按首日样本量给残差均值加权。"""
    known = np.flatnonzero(debut_n)
    if len(known) == 0:
        return np.zeros(len(wanted))
    x = np.asarray(vectors[known],dtype=float)
    y = debut_resid[known]
    w = debut_n[known]/(debut_n[known]+20)
    center = np.average(x,axis=0,weights=w)
    mean = np.average(y,weights=w)
    x -= center
    normal = (x.T*w)@x + 10*np.eye(x.shape[1])
    beta = np.linalg.solve(normal,x.T@(w*(y-mean)))
    return mean + (vectors[wanted]-center)@beta


def context(rows, index, vectors):
    """输出列为相对热度、近期曝光、首日指示、首日的公共文本分。"""
    _, ptr, _ = split(rows)
    z = np.zeros((ptr[-1],4))
    num = len(vectors)
    views, hits, chance, debut_n, debut_resid = np.zeros((5,num))
    days = np.array([r[2] for r in rows])
    for day in np.unique(days):
        lo,hi = np.searchsorted(days,day),np.searchsorted(days,day,side="right")
        group = rows[lo:hi]
        part = z[ptr[lo]:ptr[hi]]
        articles = np.fromiter((index[j] for r in group for j in r[4]),dtype=np.int64)
        unique = np.unique(articles)
        fresh = unique[debut_n[unique]==0]
        forecast = np.zeros(num)
        forecast[fresh] = ridge_score(vectors,debut_n,debut_resid,fresh)
        part[:,0] = np.log1p(hits[articles])-np.log1p(chance[articles])
        part[:,1] = np.log1p(views[articles])
        part[:,2] = debut_n[articles]==0
        part[:,3] = forecast[articles]
        # 当前日的点击信息从此处才加入缓存。其权重在次日为 1。
        if hi == len(rows):
            break
        labels = np.concatenate([r[5] for r in group])
        sizes = np.diff(ptr[lo:hi+1])
        expected = np.repeat([r[5].mean() for r in group],sizes)
        tally = np.bincount(articles,minlength=num)
        actual = np.bincount(articles,weights=labels,minlength=num)
        baseline = np.bincount(articles,weights=expected,minlength=num)
        assert np.isclose(baseline.sum(),labels.sum())
        debut_n[fresh] = tally[fresh]
        debut_resid[fresh] = (actual[fresh]-baseline[fresh])/tally[fresh]
        views = .5*views + tally
        hits = .5*hits + actual
        chance = .5*chance + baseline
    return z


def matrix(rows,news,index,vec):
    base = features(rows,news,index,vec)
    recent = context(rows,index,vec)
    assert np.array_equal(base[:,3]==0, recent[:,2]==1)
    assert np.isfinite(recent).all()
    return np.column_stack([base,recent,recent[:,2]*base[:,4]])


def loss_function(x, y, ptr, name):
    """整表损失按点击分配等权。逐正例损失对每个点击排除其他点击。"""
    starts = ptr[:-1]
    n = len(starts)
    group = np.repeat(np.arange(n),np.diff(ptr))
    m = np.add.reduceat(y,starts,dtype=int)
    assert ((m>0)&(m<np.diff(ptr))).all()
    pos = group[y]
    def evaluate(beta):
        f = x @ beta
        if name == "list":
            v = f-np.maximum.reduceat(f,starts)[group]
            p = np.exp(v)
            denom = np.add.reduceat(p,starts)
            p /= denom[group]
            p[y] -= 1/m[pos]
            value = np.log(denom).sum() - (v[y]/m[pos]).sum()
        elif name == "separate":
            neg = np.where(y,-np.inf,f)
            peak = np.maximum.reduceat(neg,starts)
            p = np.exp(neg-peak[group])
            denom = np.add.reduceat(p,starts)
            delta = (peak+np.log(denom))[pos]-f[y]
            value = (np.logaddexp(0,delta)/m[pos]).sum()
            weight = expit(delta)/m[pos]
            p *= (np.bincount(pos,weights=weight,minlength=n)/denom)[group]
            p[y] = -weight
        else:
            raise ValueError(name)
        return value/n, (p@x)/n
    return evaluate


def solve(fn,dim,reg):
    def objective(beta):
        loss,g = fn(beta)
        return loss + .5*reg*(beta@beta), g+reg*beta
    opt = minimize(objective,np.zeros(dim),jac=True,method="L-BFGS-B",
                   options=dict(maxiter=250,ftol=1.e-13,gtol=1.e-9))
    assert opt.success and np.linalg.norm(opt.jac,np.inf)<2.e-6, opt
    return opt.x


class Fold:
    def __init__(self,rows,x,day,make_pairs=True):
        self.i = sum(row[2]<day for row in rows)
        self.j = sum(row[2]<=day for row in rows)
        self.y,self.ptr,self.u = split(rows[:self.i])
        self.target = rows[self.i:self.j]
        self.yt,self.pt,self.users = split(self.target)
        a = len(self.y)
        self.raw = x[a:a+len(self.yt)]
        self.mu = x[:a].mean(0)
        self.sd = x[:a].std(0)
        self.sd[self.sd<1.e-12] = 1.
        self.train = np.ascontiguousarray((x[:a]-self.mu)/self.sd)
        self.test = (self.raw-self.mu)/self.sd
        if make_pairs:
            self.z,self.w = contrasts(self.train,self.y,self.ptr)

    def model(self,block,objective,reg,drop=()):
        cols = np.array([j for j in range(BLOCK[block]) if COLUMNS[j] not in drop])
        if objective == "pair":
            weights = fit(np.ascontiguousarray(self.z.T[cols].T),self.w,reg)
        else:
            fn=loss_function(np.ascontiguousarray(self.train.T[cols].T),self.y,self.ptr,objective)
            weights = solve(fn,len(cols),reg)
        beta = np.zeros(len(COLUMNS))
        beta[cols] = weights
        return (self.test*beta).sum(axis=1),beta
