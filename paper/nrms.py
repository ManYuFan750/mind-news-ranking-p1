"""NRMS 两级注意力，使用 GloVe 6B 300d 词向量。仅 12 日选择训练轮数。"""
from pathlib import Path
import gzip
import hashlib
import json
import re
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rank_data import data, split, HERE, DAYS
from rank_metrics import per_list

SEED = 20261217
EPOCHS = 3
BATCH = 64
THREADS = 4
GLOVE = "glove-wiki-gigaword-300.gz"
DIGEST = "29e9329ac2241937d55b852e8284e89b"


def word_vectors(tokens):
    """只展开当前标题用到的词。固定词典，不按验证语料选词或估计词频。"""
    src = next(d / GLOVE for d in [HERE, *HERE.parents] if (d / GLOVE).is_file())
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == DIGEST
    words = sorted(set(w for title in tokens for w in title))
    widx = {w: i for i, w in enumerate(words, 2)}
    vectors = np.zeros((len(words)+2, 300), dtype=np.float32)
    vectors[1] = np.random.default_rng(SEED).normal(0, 0.05, 300)
    with gzip.open(src, "rb") as f:
        assert f.readline().split() == [b"400000", b"300"]
        for line in f:
            word, _, values = line.partition(b" ")
            i = widx.get(word.decode())
            if i:
                vectors[i] = np.fromstring(values, dtype=np.float32, sep=" ")
    ids = {w: (i if vectors[i].any() else 1) for w, i in widx.items()}
    titles = [[ids[w] for w in text] or [1] for text in tokens]
    table = np.zeros((len(titles)+1, max(map(len, titles))), dtype=np.int64)
    for j, t in enumerate(titles, 1):
        table[j, :len(t)] = t
    print("Titles",len(tokens),"GloVe vocabulary matches",sum(i>1 for i in ids.values()),len(ids), flush=True)
    return torch.from_numpy(vectors), torch.from_numpy(table)


class AttentionPool(nn.Module):
    """16 个 16 维注意力头，拼接后用 200 维加性注意力池化。"""
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * 256, bias=False)
        self.pool = nn.Sequential(nn.Linear(256, 200), nn.Tanh(), nn.Linear(200, 1, bias=False))

    def forward(self, x, mask):
        b, length, _ = x.shape
        q, k, v = self.qkv(x).view(b, length, 3, 16, 16).permute(2, 0, 3, 1, 4).unbind()
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        z = att.transpose(1, 2).reshape(b, length, 256)
        weights = self.pool(z).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        return (weights.unsqueeze(-1) * z).sum(1)


class NRMS(nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.words = nn.Embedding.from_pretrained(vectors.clone(), freeze=False, padding_idx=0, sparse=True)
        self.dropout = nn.Dropout(0.2)
        self.news = AttentionPool(300)
        self.user = AttentionPool(256)

    def encode(self, table, idx):
        # 一个批次中每个标题只需编码一次。将长度相近的标题放在一起，保留全部词。
        tok = table[idx]
        size = (tok != 0).sum(1)
        order = size.argsort()
        outputs = []
        for part in order.split(384):
            ids = tok[part, :int(size[part[-1]])]
            outputs.append(self.news(self.dropout(self.words(ids)), ids != 0))
        return torch.cat(outputs)[order.argsort()]


def matrix(seqs):
    out = np.zeros((len(seqs), max(map(len,seqs))), dtype=np.int64)
    for i, t in enumerate(seqs):
        out[i, :len(t)] = t
    return out


def train_epoch(model, optimizers, table, train, rng):
    model.train()
    samples = []
    for h, c, y in train:
        if len(h) == 0:
            continue  # 空历史直接走热度回退
        neg = c[~y]
        for pos in c[y]:
            samples.append((h, [pos, *rng.choice(neg, min(4, len(neg)), replace=False)]))
    rng.shuffle(samples)
    samples.sort(key=lambda pair: len(pair[0]))
    batches = [samples[i:i+BATCH] for i in range(0,len(samples),BATCH)]
    rng.shuffle(batches)
    total = 0.
    start = time.perf_counter()
    for step, batch in enumerate(batches, 1):
        h, c = map(matrix, zip(*batch))
        joined = np.column_stack([h,c])
        idx, rev = np.unique(np.r_[0, joined.ravel()], return_inverse=True)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        z = model.encode(table, torch.from_numpy(idx[1:]))
        vectors = F.pad(z,(0,0,1,0))[torch.from_numpy(rev[1:].reshape(joined.shape))]
        user = model.user(vectors[:,:h.shape[1]], torch.from_numpy(h!=0))
        score = (user.unsqueeze(1) * vectors[:,h.shape[1]:]).sum(-1)
        score = score.masked_fill(torch.from_numpy(c==0), -torch.inf)
        loss = -score.log_softmax(1)[:,0].mean()
        loss.backward()
        for opt in optimizers:
            opt.step()
        total += loss.item()*len(batch)
        if step in (10,50) or step % 100 == 0:
            print(f"  batch {step}/{len(batches)} elapsed {time.perf_counter()-start:.1f}s",flush=True)
    return total/len(samples),len(samples)


@torch.no_grad()
def predict(model, table, test, ptr, fallback):
    model.eval()
    ids = np.unique(np.concatenate([x for h,c,_ in test for x in (h,c)]))
    lookup = torch.zeros((len(table),256))
    for part in torch.from_numpy(ids).split(1024):
        lookup[part] = model.encode(table, part)
    result = fallback.copy()
    order = sorted((i for i,t in enumerate(test) if len(t[0])), key=lambda i:len(test[i][0]))
    for start in range(0,len(order),BATCH):
        batch = order[start:start+BATCH]
        h = torch.from_numpy(matrix([test[i][0] for i in batch]))
        u = model.user(lookup[h], h!=0)
        for v,i in zip(u,batch):
            result[ptr[i]:ptr[i+1]] = (lookup[test[i][1]] @ v).numpy()
    return result


def main():
    start = time.perf_counter()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, news, *_ = data()
    articles = sorted(set(j for r in rows for seq in r[3:5] for j in seq))
    idx = {j: i for i,j in enumerate(articles,1)}
    tokens = [re.findall(r"\w+|[^\w\s]", news[j][2].lower()) for j in articles]
    vectors, table = word_vectors(tokens)
    seqs = [(np.array([idx[j] for j in h], dtype=np.int64),
             np.array([idx[j] for j in c]),y) for _,_,_,h,c,y in rows]
    log = dict(seed=SEED, torch=str(torch.__version__), epochs=EPOCHS, md5=DIGEST, stages=[])
    for day in DAYS[-2:]:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        m = sum(r[2]<day for r in rows)
        n = sum(r[2]<=day for r in rows)
        y,ptr,_ = split(rows[m:n])
        import collections
        counts, hits = collections.Counter(), collections.Counter()
        for _,_,_,_,c,labels in rows[:m]:
            counts.update(c)
            hits.update(j for j,v in zip(c,labels) if v)
        p = hits.total()/counts.total()
        fallback = np.array([(hits[j]+20*p)/(counts[j]+20) for r in rows[m:n] for j in r[4]])
        model = NRMS(vectors)
        optimizers = [torch.optim.Adam([*model.news.parameters(),*model.user.parameters()], lr=0.001),
                      torch.optim.SparseAdam(model.words.parameters(),lr=0.001)]
        scores = []
        tuning = day == DAYS[-2]
        end = EPOCHS if tuning else log["selected_epoch"]
        for epoch in range(1,end+1):
            loss, n_train = train_epoch(model, optimizers, table, seqs[:m], rng)
            record = dict(day=day, epoch=epoch, train_clicks=n_train, loss=loss)
            if tuning or epoch == end:
                rank = predict(model,table,seqs[m:n],ptr,fallback)
                metrics = per_list(y,rank,ptr).mean(0)
                record["metrics"] = metrics.tolist()
                scores.append(metrics[0])
                if not tuning or metrics[0] >= max(scores):
                    if tuning and np.argmax(scores) == len(scores)-1:
                        log["selected_epoch"] = epoch
                    if not tuning or log["selected_epoch"] == epoch:
                        np.savez_compressed(HERE/f"nrms_{day[-2:]}.npz", scores=rank, ptr=ptr,
                                            ids=[r[0] for r in rows[m:n]])
            log["stages"].append(record)
            print(record, f"total {time.perf_counter()-start:.1f}s",flush=True)
            (HERE/"nrms_log.json").write_text(json.dumps(log,indent=2),encoding="utf8")
    print("NRMS complete",flush=True)


if __name__ == "__main__":
    main()
