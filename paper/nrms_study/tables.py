"""Generate Appendix D from aggregate results. No raw data or PyTorch needed."""
from pathlib import Path
import csv
import statistics

HERE = Path(__file__).resolve().parent
SEEDS = [20261217, 20261218, 20261219]


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data):
    rows = [" & ".join(row) + r" \\" for row in data]
    (HERE.parent / name).write_text("\n".join(rows) + "\n", encoding="utf8")


def main():
    runs = [r for r in read("all_runs.csv") if r["date"] == "13"]
    scores = {r["model"]: r for r in read("scores.csv")}
    pairs = {r["comparison"]: r for r in read("paired.csv") if r["metric"] == "ndcg5"}
    settings = [("title", "标题"), ("abstract", "标题与摘要均值"), ("semantic", "课程向量与线性投影")]
    rows = []
    for mode, label in settings:
        epochs = {}
        for tag in ("e3", "best"):
            subset = sorted((r for r in runs if r["inputs"] == mode and r["setting"] == tag),
                            key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in subset] == SEEDS
            stats = scores[f"{mode}_{tag}"]
            vals = [float(r["ndcg5"]) for r in subset]
            assert abs(statistics.mean(vals) - float(stats["ndcg5"])) < 1e-10
            assert abs(statistics.stdev(vals) - float(stats["ndcg5_seed_sd"])) < 1e-10
            assert abs(statistics.mean(float(r["auc"]) for r in subset) - float(stats["auc"])) < 1e-10
            epochs[tag] = [r["epochs"] for r in subset]
            if tag == "e3":
                assert all(epoch == "3" for epoch in epochs[tag])
        best, early = scores[mode + "_best"], scores[mode + "_e3"]
        rows.append([label, " / ".join(epochs["best"]),
                     "%.5f" % float(early["ndcg5"]), "%.5f" % float(best["ndcg5"]),
                     "%.5f" % float(best["ndcg5_seed_sd"]), "%.5f" % float(best["auc"])])
    write("nrms_scores.tex", rows)
    diffs = []
    for key, label in [
        ("title_best - title_e3", "标题版选轮后与固定三轮"),
        ("abstract_e3 - title_e3", "摘要版与标题版（均固定三轮）"),
        ("abstract_best - title_best", "摘要版与标题版（各自选轮）"),
        ("semantic_best - cosine", "课程向量版选轮后与直接余弦")]:
        a, b = key.split(" - ")
        entry = pairs[key]
        gap, low, high = [float(entry[field]) for field in ("difference", "lower", "upper")]
        assert abs(float(scores[a]["ndcg5"]) - float(scores[b]["ndcg5"]) - gap) < 1e-10
        assert abs(statistics.mean(float(entry[str(seed)]) for seed in SEEDS) - gap) < 1e-10
        diffs.append([label, f"$ {gap:+.5f} $", f"$[{low:.5f}, {high:.5f}]$"])
    write("nrms_contrasts.tex", diffs)


if __name__ == "__main__":
    main()
