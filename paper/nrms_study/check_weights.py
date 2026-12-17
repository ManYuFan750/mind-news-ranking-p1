"""Reload each chosen checkpoint and compare its scores against archived predictions."""
import argparse
import json

from run import BASE, PAPER, SEEDS, prepare, nrms, torch, np
from semantic import SemanticNRMS


def check(mode, seeds, stages):
    rows, seqs, vectors, table = prepare(mode)
    for seed in seeds:
        path = BASE/"runs"/mode/str(seed)
        log = json.loads((path/"progress.json").read_text("utf8"))
        assert log["complete"]
        torch.set_num_threads(log["threads"])
        for stage in stages:
            d = 12 if stage=="validation" else 13
            shot = torch.load(path/(stage+".pt"),map_location="cpu",weights_only=True)
            assert (shot["mode"],shot["seed"],shot["epoch"]) == (mode,seed,log["selected_epoch"])
            model = SemanticNRMS() if mode=="semantic" else nrms.NRMS(vectors)
            model.load_state_dict(shot["model"],strict=True)
            if mode=="abstract":
                assert torch.equal(model.words.weight.detach()[1-len(table):],vectors[1-len(table):])
            with np.load(PAPER/f"linear_{d}.npz",allow_pickle=False) as a:
                sel = [i for i,r in enumerate(rows) if r[2]==f"2019-11-{d}"]
                assert list(a["ids"].astype(str)) == [rows[i][0] for i in sel]
                pred = nrms.predict(model,table,[seqs[i] for i in sel],a["ptr"],a["Popularity"])
            with np.load(path/f"{stage}_best.npz",allow_pickle=False) as b:
                diff = float(np.max(np.abs(pred-b["scores"])))
                print(mode,seed,stage,shot["epoch"],"max. score error",diff,flush=True)
                np.testing.assert_allclose(pred,b["scores"],atol=2e-6,rtol=1e-6)
            del shot, model


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["title","abstract","semantic"])
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--refit-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for mode in ([args.mode] if args.mode else ["title","abstract","semantic"]):
        check(mode,[args.seed] if args.seed else SEEDS,
              ["refit"] if args.refit_only else ["validation","refit"])
