"""Re-evaluate every finished run with a greedy policy (epsilon 0) and save eval_greedy.json in its folder.

Why: max_a Q(s, a) estimates the value of the GREEDY policy, but the evaluations during training follow an
epsilon-greedy policy (5% random actions, as in the paper), whose return is a bit lower. Part of the measured
"bias" is then exploration, not overestimation. With epsilon 0 the comparison is like for like.

    python3 claim_b/reeval_greedy.py                      # all runs in MODELS/, 4 runs at a time on the CPU
    python3 claim_b/reeval_greedy.py --workers 6 --episodes 100

Uses q_last.pt (the network at 5M steps) and the same fresh environment seed as final.json, so the numbers are
directly comparable to final.json["last"]. Runs that already have eval_greedy.json are skipped, so it can be
stopped and started again.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import dqn_minatar as m  # noqa: E402


def reeval(job):
    run, episodes = job
    torch.set_num_threads(1)
    cfg = SimpleNamespace(**json.load(open(os.path.join(run, "config.json")))["args"])
    cfg.eval_eps = 0.0
    env, actions = m.make_env(cfg.game, 0, cfg)
    q = m.MinAtarQ(env.state_shape()[2], len(actions), cfg.net)
    q.load_state_dict(torch.load(os.path.join(run, "q_last.pt"), map_location="cpu"))
    q.eval()
    t0 = time.time()
    res = m.evaluate(q, cfg, torch.device("cpu"), episodes, seed=20_000 + cfg.seed)
    res.update(eps=0.0, weights="q_last.pt", env_seed=20_000 + cfg.seed)
    tmp = os.path.join(run, "eval_greedy.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, os.path.join(run, "eval_greedy.json"))
    return run, res, time.time() - t0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=os.path.join(ROOT, "MODELS"))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    runs = sorted(d for d in glob.glob(os.path.join(a.models, "*", "minatar_*"))
                  if os.path.exists(os.path.join(d, "done")))
    todo = [d for d in runs if not os.path.exists(os.path.join(d, "eval_greedy.json"))]
    print(f"{len(runs)} finished runs, {len(todo)} still to evaluate ({a.episodes} episodes each, "
          f"{a.workers} at a time)", flush=True)
    with Pool(a.workers) as pool:
        for i, (run, res, dt) in enumerate(pool.imap_unordered(reeval, [(d, a.episodes) for d in todo]), 1):
            print(f"[{i}/{len(todo)}] {os.path.basename(run):32s} score {res['mean_score']:6.1f}  "
                  f"bias {res['bias']:+.3f}  ({dt / 60:.1f} min)", flush=True)
    print("done")
