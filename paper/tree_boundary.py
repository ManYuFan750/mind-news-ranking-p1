"""补充核查只用两个验证日，保留原先确定的比较配置。"""
import csv
from tree_screen import (HERE, DATES, get_rows, digest, matrix, read_json, plan_hash,
                         Fold, fit_tree, score, per_list)


def main():
    plan = read_json("tree_selection.json")
    rows, *aux = get_rows(DATES)
    assert plan["plan"] == plan_hash() and digest(rows) == plan["sample"]
    features = matrix(rows, *aux)
    model = "LambdaMART"
    chosen = plan["selected"][model]
    assert chosen["trees"] == 240
    out = []
    for day in DATES[-2:]:
        f = Fold(rows, features, day, make_pairs=False)
        booster = fit_tree(f, model, chosen["leaves"], 480)
        for t in (240, 360, 480):
            _, pred = score(f, booster, t)
            v = per_list(f.yt, pred, f.pt)[:, 0].mean()
            if t == 240:
                assert abs(v - chosen["ndcg5_" + day[-2:]]) < 1e-11
            out.append(dict(date=day, model=model, leaves=chosen["leaves"], trees=t, ndcg5=v))
            print(out[-1], flush=True)
    with (HERE/"tree_boundary.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
