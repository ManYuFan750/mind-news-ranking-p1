"""One frozen 300-d GloVe summary token per nonempty, in-vocabulary abstract."""
from pathlib import Path
import gzip
import hashlib
import re
import os

import numpy as np
import torch
import nrms


def means(items, texts):
    # Cache is only an acceleration. Preserve the mapping to article IDs and text.
    digest = hashlib.sha256(nrms.DIGEST.encode())
    for name, text in zip(items, texts):
        digest.update((name+"\t"+text+"\n").encode("utf8"))
    cache = Path(__file__).parent / ("abstract_"+digest.hexdigest()[:20]+".npy")
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    tokens = [re.findall(r"\w+|[^\w\s]", text.lower()) for text in texts]
    vocab = {word for seq in tokens for word in seq}
    src = next(d/nrms.GLOVE for d in [nrms.HERE, *nrms.HERE.parents] if (d/nrms.GLOVE).is_file())
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == nrms.DIGEST
    found = {}
    with gzip.open(src, "rb") as stream:
        assert stream.readline().split() == [b"400000", b"300"]
        for line in stream:
            key, _, vals = line.partition(b" ")
            key = key.decode()
            if key in vocab:
                found[key] = np.fromstring(vals, dtype=np.float32, sep=" ")
    avg = np.zeros((len(items),300), dtype=np.float32)
    for i, tok in enumerate(tokens):
        words = [found[w] for w in tok if w in found]
        if words:
            avg[i] = np.mean(words, axis=0)
    tmp = cache.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, avg)
    tmp.replace(cache)
    return avg


def append_abstract(items, news, vectors, table):
    avg = means(items, [news[item][3].strip() for item in items])
    assert len(table) == 1 + len(items) and avg.shape == (len(items),300)
    extra = torch.from_numpy(avg)
    present = extra.ne(0).any(dim=1)
    print("Encodable abstracts:", int(present.sum()), "/", len(items), flush=True)
    # nrms.NRMS.encode() assumes left alignment, so append after the last word.
    length = table.ne(0).sum(1)
    new_table = torch.nn.functional.pad(table, (0,1))
    rows = present.nonzero().flatten()+1
    new_table[rows,length[rows]] = len(vectors) + rows - 1
    assert torch.equal(new_table.ne(0).sum(1)[1:],length[1:]+present.long())
    return torch.cat([vectors,extra],0), new_table


def freeze_extra(model, table):
    # SparseAdam must never train an article-specific ID. Drop all ID gradients
    # for the appended block, including those of news seen only at evaluation.
    start = model.words.num_embeddings - (len(table)-1)
    def only_title_words(gradient):
        flat = gradient.coalesce()
        ii = flat.indices()
        keep = ii[0] < start
        return torch.sparse_coo_tensor(ii[:,keep],flat.values()[keep],gradient.shape,
                                       is_coalesced=True)
    model.words.weight.register_hook(only_title_words)
