"""Verify frozen scores and recompute paired comparisons without PyTorch."""
from pathlib import Path
import sys
import json
import csv

import numpy as np

BASE = Path(__file__).resolve().parent
PAPER = BASE.parent
sys.path.insert(0, str(PAPER))
from rank_metrics import METRICS, per_list, paired_ci

SEEDS = (20261217, 20261218, 20261219)
MODES = ("title","abstract","semantic")
TAGS = ("e3","best")


def write_csv(name, rows):
    with (BASE / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def compare(a, b, users, which):
    deltas = a-b
    seed_gaps = deltas.mean(axis=1)
    pointwise = deltas.mean(axis=0)
    intervals = paired_ci(pointwise, users, reps=2000)
    return [dict(comparison=which, metric=name, difference=pointwise[:,j].mean(),
                 lower=intervals[0,j], upper=intervals[1,j],
                 **{str(s):seed_gaps[i,j] for i,s in enumerate(SEEDS)})
            for j,name in enumerate(METRICS)]


def collect():
    bases = {d:dict(np.load(PAPER/f"linear_{d}.npz", allow_pickle=False)) for d in [12,13]}
    vals = {m+"_"+t: [] for m in MODES for t in TAGS}
    records, summaries = [], []
    for mode in MODES:
        for seed in SEEDS:
            folder = BASE / "runs" / mode / str(seed)
            log = json.loads((folder/"progress.json").read_text("utf8"))
            assert log["complete"] and log["mode"] == mode and log["seed"] == seed
            curve = [r["metrics"][0] for r in log["validation"]]
            selected = int(np.argmax(curve))+1
            assert selected == log["selected_epoch"] and len(curve) == min(20, selected+4)
            assert len(log["refit"]) == max(3,selected)
            for day,stage in [(12,"validation"),(13,"refit")]:
                base = bases[day]
                ids,ptr,labels = base["ids"],base["ptr"],base["labels"]
                empty = np.repeat(base["history"]==0,np.diff(ptr))
                for tag in TAGS:
                    epoch = 3 if tag == "e3" else selected
                    with np.load(folder/f"{stage}_{tag}.npz",allow_pickle=False) as arch:
                        assert np.array_equal(arch["ids"],ids) and np.array_equal(arch["ptr"],ptr)
                        sc = arch["scores"]
                    assert np.isfinite(sc).all() and np.array_equal(sc[empty],base["Popularity"][empty])
                    mat = per_list(labels,sc,ptr)
                    assert np.allclose(mat.mean(0),log[stage][epoch-1]["metrics"],rtol=0,atol=1e-12)
                    if day == 13:
                        vals[mode+"_"+tag].append(mat)
                    if tag=="e3" and mode=="title" and seed==SEEDS[0]:
                        with np.load(PAPER/f"nrms_{day}.npz",allow_pickle=False) as old:
                            print(day,"max |score - original|",float(np.max(abs(sc-old["scores"]))))
                    records.append(dict(inputs=mode, seed=seed, date=day, setting=tag,
                                        epochs=epoch, **dict(zip(METRICS,mat.mean(0)))))
    base = bases[13]
    vals = {k:np.stack(x) for k,x in vals.items()}
    vals["cosine"] = per_list(base["labels"],base["Cosine"],base["ptr"])[None,:,:]
    for k,arr in vals.items():
        score = arr.mean(1)
        mean = score.mean(0)
        summaries.append(dict(model=k, **dict(zip(METRICS,mean)),
                              ndcg5_seed_sd=score[:,0].std(ddof=1) if len(score)>1 else ""))
        print(k, mean)
    comparisons = []
    for a,b in [("title_best","title_e3"), ("abstract_e3","title_e3"),
                ("abstract_best","title_best"),("abstract_best","abstract_e3"),
                ("title_best","cosine"),("abstract_best","cosine"),
                ("semantic_best","cosine"),("semantic_best","title_best"),
                ("semantic_best","semantic_e3")]:
        result = compare(vals[a],vals[b],base["users"],a+" - "+b)
        print(result[0])
        comparisons.extend(result)
    mask = base["history"]>0
    for mode in MODES:
        comparisons.extend(compare(vals[mode+"_best"][:,mask],vals["cosine"][:,mask],
                                   base["users"][mask],mode+"_best - cosine (with history)"))
    write_csv("all_runs.csv",records)
    write_csv("scores.csv",summaries)
    write_csv("paired.csv",comparisons)


if __name__=="__main__":
    collect()
