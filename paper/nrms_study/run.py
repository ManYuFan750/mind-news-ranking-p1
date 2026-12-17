"""Repeat the NRMS benchmark. Always run from a fresh process per seed/condition."""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
PAPER = BASE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER.parent / ".nrms_cpu"))
import numpy as np
import torch
import nrms
from rank_metrics import per_list, METRICS
from rank_data import data, split

SEEDS = (20261217, 20261218, 20261219)
LIMIT, WAIT, LR = 20, 4, 0.001
TOKEN = re.compile(r"\w+|[^\w\s]")


def prepare(mode):
    rows, news, lookup, embeddings = data()
    items = sorted({j for row in rows for s in row[3:5] for j in s})
    num = {j: k for k, j in enumerate(items, 1)}
    titles = [TOKEN.findall(news[j][2].lower()) for j in items]
    # Keep the original fixed pretrained vocabulary and its OOV initialization
    # across seeds. Only the model, shuffling, negatives and dropout vary.
    if mode == "semantic":
        vectors = None
        table = torch.zeros(len(items)+1,384)
        table[1:] = torch.from_numpy(embeddings[[lookup[item] for item in items]])
        assert torch.allclose(table[1:].norm(dim=1), torch.ones(len(items)),atol=2e-6)
    else:
        vectors, table = nrms.word_vectors(titles)
    if mode == "abstract":
        from abstract_input import append_abstract
        vectors, table = append_abstract(items, news, vectors, table)
    seqs = [(np.array([num[j] for j in h], dtype=np.int64),
             np.array([num[j] for j in c]), y) for _, _, _, h, c, y in rows]
    return rows, seqs, vectors, table


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), "utf8")
    tmp.replace(path)


def run(mode, seed, threads):
    start = time.perf_counter()
    out = BASE / "runs" / mode / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    logpath = out / "progress.json"
    needed = [out/f"{s}{tail}" for s in ("validation","refit")
              for tail in (".pt","_best.npz","_e3.npz")]
    if (logpath.exists() and json.loads(logpath.read_text("utf8")).get("complete")
            and all(p.is_file() for p in needed)):
        print("Already complete:", mode, seed)
        return
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report = dict(mode=mode, seed=seed, threads=threads, torch=str(torch.__version__),
                  device="cpu", lr=LR, batch=nrms.BATCH, glove_md5=nrms.DIGEST,
                  fixed_oov_seed=nrms.SEED, max_epochs=LIMIT, patience=WAIT,
                  metric_order=METRICS, validation=[], refit=[], complete=False)
    write_json(logpath, report)
    rows, seqs, vectors, table = prepare(mode)
    report.update(n_items=len(table)-1, embedding_shape=list((table if vectors is None else vectors).shape))
    if mode == "semantic":
        report.update(glove_md5=None,fixed_oov_seed=None,encoder="all-MiniLM-L6-v2 + projection")
    print("Starting", mode, seed, report["embedding_shape"], flush=True)
    for d in (12, 13):
        valid = d == 12
        stage = "validation" if valid else "refit"
        day = f"2019-11-{d}"
        m = sum(r[2] < day for r in rows)
        n = sum(r[2] <= day for r in rows)
        assert (m, n - m) == ((12485, 6836) if valid else (19321, 6327))
        labels, ptr, _ = split(rows[m:n])
        ids = np.array([r[0] for r in rows[m:n]])
        counts, hits = Counter(), Counter()
        for _, _, _, _, cand, y in rows[:m]:
            counts.update(cand)
            hits.update(j for j, click in zip(cand, y) if click)
        p = hits.total() / counts.total()
        fallback = np.array([(hits[j]+20*p)/(counts[j]+20) for r in rows[m:n] for j in r[4]])
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if mode == "semantic":
            from semantic import SemanticNRMS
            model = SemanticNRMS()
        else:
            model = nrms.NRMS(vectors)
        if mode == "abstract":
            from abstract_input import freeze_extra
            freeze_extra(model, table)
        optimizers = [torch.optim.Adam([*model.news.parameters(), *model.user.parameters()], lr=LR)]
        if mode != "semantic":
            optimizers.append(torch.optim.SparseAdam(model.words.parameters(), lr=LR))
        best = -float("inf")
        stop = LIMIT if valid else max(3, report["selected_epoch"])
        for epoch in range(1, stop+1):
            t = time.perf_counter()
            loss, cnt = nrms.train_epoch(model, optimizers, table, seqs[:m], rng)
            assert cnt == (18107 if valid else 28407) and np.isfinite(loss)
            if mode == "abstract":
                assert torch.equal(model.words.weight.detach()[1-len(table):], vectors[1-len(table):])
            rec = dict(epoch=epoch, train_clicks=cnt, loss=loss)
            if valid or epoch in (3, report["selected_epoch"]):
                score = nrms.predict(model, table, seqs[m:n], ptr, fallback)
                metrics = per_list(labels, score, ptr).mean(0)
                assert np.all(np.isfinite(metrics))
                rec["metrics"] = metrics.tolist()
                if valid and metrics[0] > best:
                    best = float(metrics[0])
                    report["selected_epoch"] = epoch
                if epoch == 3 or epoch == report["selected_epoch"]:
                    for tag in (["e3"] if epoch == 3 else []) + (["best"] if epoch == report["selected_epoch"] else []):
                        np.savez_compressed(out/f"{stage}_{tag}.npz", ids=ids, ptr=ptr, scores=score)
                if epoch == report["selected_epoch"]:
                    tmp = out/f"{stage}.partial"
                    torch.save(dict(mode=mode, seed=seed, epoch=epoch,
                                    model=model.state_dict()), tmp)
                    tmp.replace(out/f"{stage}.pt")
            rec["seconds"] = round(time.perf_counter()-t, 2)
            report[stage].append(rec)
            report["seconds"] = round(time.perf_counter()-start, 2)
            write_json(logpath, report)
            print(stage, rec, "best", report["selected_epoch"], flush=True)
            if valid and epoch-report["selected_epoch"] >= WAIT:
                break
        del optimizers, model
    report["complete"] = True
    write_json(logpath, report)
    print("Complete", seed, mode, report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["title", "abstract", "semantic"])
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    run(args.mode, args.seed, args.threads)
