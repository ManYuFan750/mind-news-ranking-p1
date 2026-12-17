"""Dispatch at most three CPU jobs, keeping the original single seed reproducible."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
from pathlib import Path
import sys
from datetime import datetime

BASE = Path(__file__).resolve().parent


def one(job):
    mode, seed = job
    path = BASE/"runs"/mode/str(seed)
    path.mkdir(parents=True, exist_ok=True)
    # Use the same CPU thread count for the two runs with the same seed.
    threads = 4 if seed == 20261217 else 2
    print(datetime.now(), mode, seed, "starting", flush=True)
    with (path/"console.txt").open("a", encoding="utf8") as f:
        ret = subprocess.run([sys.executable, "-u", "-B", "-X", "utf8", str(BASE/"run.py"),
                              mode, str(seed), "--threads", str(threads)], stdout=f,
                             stderr=subprocess.STDOUT)
    print(datetime.now(), mode, seed, "return code", ret.returncode, flush=True)
    return ret.returncode


if __name__ == "__main__":
    jobs = [(m, s) for m in ("title", "abstract") for s in (20261217,20261218,20261219)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(one, jobs))
    sys.exit(int(any(results)))
