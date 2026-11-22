"""Watch a trained MinAtar agent play one game.

    python3 src/watch_minatar.py MODELS/runs_paper_asterix/minatar_asterix_dqn_s0            # last network, saves an mp4 and opens it
    python3 src/watch_minatar.py MODELS/runs_paper_asterix/minatar_asterix_dqn_s0 --best     # the best network (q_best.pt)
    python3 src/watch_minatar.py MODELS/runs_paper_asterix/minatar_asterix_dqn_s0 --live     # window instead of a video (q to quit)

Settings (game, network, action set) are read from the run's config.json. Each 10x10 cell is drawn in
the colour of the object in it; the agent plays with epsilon 0.05, as in the evaluations.
"""
import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import dqn_minatar as m

# one colour per object channel (BGR for OpenCV)
PALETTE = [(80, 200, 255), (60, 60, 230), (90, 220, 90), (230, 160, 60), (200, 80, 200), (60, 220, 220),
           (240, 240, 240), (120, 120, 255), (255, 120, 120), (150, 200, 150)]


def draw(state, text, cell=40):
    """(10,10,C) bool grid -> colour image with a caption bar."""
    h, w, c = state.shape
    img = np.zeros((h, w, 3), np.uint8)
    for k in range(c):  # later channels drawn on top
        img[state[:, :, k].astype(bool)] = PALETTE[k % len(PALETTE)]
    img = cv2.resize(img, (w * cell, h * cell), interpolation=cv2.INTER_NEAREST)
    bar = np.full((36, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run folder, e.g. runs_paper_asterix/minatar_asterix_dqn_s0")
    p.add_argument("--best", action="store_true", help="use q_best.pt instead of q_last.pt")
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=1500)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--out", default=None, help="video file (default: <game>_<algo>_s<seed>.mp4)")
    p.add_argument("--live", action="store_true")
    a = p.parse_args()

    cfg = SimpleNamespace(**json.load(open(os.path.join(a.run, "config.json")))["args"])
    env, actions = m.make_env(cfg.game, 30_000 + a.seed, cfg)
    q = m.MinAtarQ(env.state_shape()[2], len(actions), cfg.net)
    weights = os.path.join(a.run, "q_best.pt" if a.best else "q_last.pt")
    q.load_state_dict(torch.load(weights, map_location="cpu"))
    q.eval()
    name = f"{cfg.game} {cfg.algo} s{cfg.seed} ({'best' if a.best else 'last'})"
    out = a.out or f"{cfg.game}_{cfg.algo}_s{cfg.seed}{'_best' if a.best else ''}.mp4"

    rng = np.random.default_rng(a.seed)
    env.reset()
    writer, score, quit_ = None, 0.0, False
    with torch.no_grad():
        for t in range(a.max_steps):
            frame = draw(env.state(), f"{name}   score {score:.0f}   step {t}")
            if a.live:
                cv2.imshow("MinAtar", frame)
                quit_ = cv2.waitKey(int(1000 / a.fps)) & 0xFF == ord("q")
            else:
                if writer is None:
                    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if quit_:
                break
            if rng.random() < a.eps:
                act = int(rng.integers(len(actions)))
            else:
                act = int(q(torch.as_tensor(m.obs_of(env)).unsqueeze(0)).argmax())
            r, term = env.act(actions[act])
            score += r
            if term:
                break
    if writer is not None:
        writer.write(draw(env.state(), f"{name}   final score {score:.0f}"))
        writer.release()
    print(f"{name}: score {score:.0f} in {t + 1} steps")
    if not a.live:
        print("video:", os.path.abspath(out))
        if sys.platform == "darwin":
            subprocess.run(["open", out])
