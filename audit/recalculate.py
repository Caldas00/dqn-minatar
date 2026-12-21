"""Offline audit. Run from any directory with Python, NumPy and pandas."""
from pathlib import Path
from itertools import product
from zipfile import ZipFile
import hashlib
import json
import pickletools
import re

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODELS = ROOT / "MODELS"
KEY = ["experiment", "seed"]


def read(path):
    return json.loads(path.read_text())


def rank_corr(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = (pd.Series(v[valid]).rank() for v in (x, y))
    return a.corr(b) if min(a.nunique(), b.nunique()) > 1 else np.nan


def checkpoint(path):
    """Inspect only archive metadata and float storages. Never execute pickle."""
    digest = hashlib.sha256()
    with ZipFile(path) as z:
        prefix = z.namelist()[0].split("/")[0]
        meta = z.read(f"{prefix}/data.pkl")
        names = [arg for _, arg, _ in pickletools.genops(meta)
                 if isinstance(arg, str) and arg.endswith((".weight", ".bias"))]
        expected = [f"net.{i}.{k}" for i in (0, 2, 4, 7, 9) for k in ("weight", "bias")]
        assert names == expected and b"FloatStorage" in meta
        n = 0
        for i in range(len(names)):
            data = z.read(f"{prefix}/data/{i}")
            digest.update(data)
            assert np.isfinite(np.frombuffer(data, dtype="<f4")).all()
            n += len(data) // 4
    return n, digest.hexdigest()


def extract(folder):
    config = read(folder / "config.json")
    args = dict(config["args"])
    args.setdefault("reward_noise", 0.0)
    exp = folder.parent.name
    ident = dict(experiment=exp, game=args["game"], algorithm=args["algo"], seed=args["seed"])
    total = args["total_steps"]
    interval = args["eval_every"]
    rows = pd.read_csv(folder / "eval.csv")
    final = read(folder / "final.json")
    greedy_path = folder / "eval_greedy.json"
    greedy = read(greedy_path) if greedy_path.exists() else {}
    per = rows.loc[rows.step < total]
    assert list(per.step) == list(range(interval, total, interval))
    assert list(rows.step) in [list(per.step), [*per.step, total]]
    assert per.n_episodes.eq(args["eval_episodes"]).all()
    assert rows.loc[rows.step == total, "n_episodes"].eq(args["final_eval_episodes"]).all()
    assert (rows.n_states > 0).all() and np.isfinite(rows.to_numpy()).all()
    assert np.allclose(rows.bias, rows.mean_maxq - rows.mean_return)
    for endpoint in [*final.values(), *([greedy] if greedy else [])]:
        assert np.isclose(endpoint["bias"], endpoint["mean_maxq"] - endpoint["mean_return"])
        assert endpoint["n_episodes"] == args["final_eval_episodes"]
    assert final["last"]["step"] == total
    peak_row = per.loc[per.mean_score.idxmax()]
    assert np.isclose(final["best"]["selection_score"], peak_row.mean_score)
    assert final["best"]["step"] in per.loc[per.mean_score == peak_row.mean_score, "step"].values
    if greedy:
        assert (greedy["weights"], greedy["eps"], greedy["env_seed"]) == ("q_last.pt", 0, 20000 + args["seed"])
    m = dict(final_score=final["last"]["mean_score"], selected_score=final["best"]["mean_score"],
             final_bias=final["last"]["bias"], final_q=final["last"]["mean_maxq"],
             final_return=final["last"]["mean_return"], greedy_score=greedy.get("mean_score", np.nan),
             greedy_bias=greedy.get("bias", np.nan))
    score = per.mean_score.to_numpy()
    bias = per.mean_maxq.to_numpy() - per.mean_return.to_numpy()
    late = per.step > total * 0.8
    pos, neg = bias[bias > 0], bias[bias < 0]
    area = np.trapezoid(score, per.step)
    m.update(peak=score.max(), late_mean=score[late].mean(), late_sd=score[late].std(ddof=1),
             auc=area, auc_per_step=area/(per.step.iloc[-1]-per.step.iloc[0]),
             drawdown=max(np.maximum.accumulate(score)-score),
             selected_final_gap=m["selected_score"]-m["final_score"], peak_final_gap=score.max()-m["final_score"],
             signed_bias=bias.mean(), abs_bias=np.abs(bias).mean(), late_bias=bias[late].mean(),
             positive_fraction=len(pos)/len(bias), negative_fraction=len(neg)/len(bias),
             positive_magnitude=pos.mean() if len(pos) else np.nan,
             negative_magnitude=-neg.mean() if len(neg) else np.nan,
             first20_score=score[per.step <= total * 0.2].mean())
    for name, values in [("q", per.mean_maxq), ("bias", bias), ("return", per.mean_return)]:
        dx, dy = np.diff(values), np.diff(score)
        for lag in (0, 1, 2):
            m[f"rho_{name}_{lag}"] = rank_corr(dx[:len(dx)-lag], dy[lag:])
    files = sorted(p.name for p in folder.iterdir() if p.is_file())
    run_id = folder.relative_to(MODELS).as_posix()
    inv = dict(**ident, run_id=run_id, done=(folder/"done").exists(), steps=total, periodic=len(per),
               csv_final=int(rows.step.iloc[-1] == total), files=" ".join(files),
               best_step=final["best"]["step"], best_copy_age=final["best"]["step"] % args["target_update"],
               eval_hash=hashlib.sha256((folder/"eval.csv").read_bytes()).hexdigest(),
               seconds=int(re.search(r"\d+", (folder/"done").read_text()).group()),
               python=config["python"], torch=config["torch"], commit=config["git_commit"], **{
                   k:v for k,v in args.items() if k not in ("seed","game","algo")})
    for key in ("best", "last"):
        path = folder / f"q_{key}.pt"
        if path.exists():
            inv["parameters"], inv[key+"_tensor_hash"] = checkpoint(path)
    if (folder / "train.csv").exists():
        log = pd.read_csv(folder / "train.csv")
        ep = pd.read_csv(folder / "episodes.csv")
        assert list(log.step) == list(range(0, total, args["log_every"]))
        assert ep.step.is_monotonic_increasing and ep.step.is_unique
        assert np.array_equal(ep.length.cumsum(), ep.step+1)
        first_copy = ((args["learning_starts"]+args["target_update"]-1)//args["target_update"])*args["target_update"]
        ages = np.where(log.step < first_copy, log.step, log.step % args["target_update"])
        inv.update(episode_rows=len(ep), train_rows=len(log), last_episode_step=ep.step.iloc[-1],
                   at_train_cap=int((ep.length==args["train_max_steps"]).sum()),
                   age_errors=int((log.steps_since_copy != ages).sum()),
                   train_nonfinite_after_warmup=int((~np.isfinite(log.loc[log.step >= args["learning_starts"]])).sum().sum()))
    return inv, dict(**ident, **m), rows.assign(run_id=run_id)


def inference(values):
    d = np.asarray(values.dropna(), float)
    n = len(d)
    result = dict(n=n, delta=np.nan, low=np.nan, high=np.nan, dz=np.nan, exact_p=np.nan)
    if not n:
        return result
    mean = d.mean()
    result["delta"] = mean
    if n > 1:
        sd = d.std(ddof=1)
        # Two-sided Student t .975 for 1 through 5 degrees of freedom.
        crit = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582)[n-2]
        margin = crit * sd / np.sqrt(n)
        result.update(low=mean-margin, high=mean+margin, dz=mean/sd if sd else np.nan)
    flips = np.array(list(product([-1, 1], repeat=n)))
    result["exact_p"] = np.mean(np.abs((flips*d).mean(axis=1)) >= abs(mean)-1e-12)
    return result


def main():
    directories = sorted({p.parent for p in MODELS.rglob("*") if p.is_file()})
    inventories, metrics, curves = zip(*(extract(d) for d in directories))
    inv, runs = pd.DataFrame(inventories), pd.DataFrame(metrics)
    assert inv.done.all() and inv.eval_hash.is_unique and inv.run_id.is_unique
    args = set(read(directories[0]/"config.json")["args"]) | {"reward_noise"}
    for _, pair in inv.groupby(KEY):
        assert set(pair.algorithm) == {"dqn", "double"} and len(pair) == 2
        assert all(pair[k].nunique(dropna=False) == 1 for k in (args-{"algo","out"}) | {"torch","python"})
    inv.to_csv(OUT/"inventory.csv", index=False)
    runs.to_csv(OUT/"seed_metrics.csv", index=False)
    numeric = list(runs.columns[4:])
    groups = runs.groupby(["experiment", "algorithm"])[numeric].mean()
    groups.to_csv(OUT/"group_means.csv")
    paired = runs.set_index(KEY+["algorithm"])[numeric].unstack("algorithm")
    diffs = paired.xs("double",axis=1,level=1)-paired.xs("dqn",axis=1,level=1)
    diffs.to_csv(OUT/"paired_seeds.csv")
    stats = []
    for exp, part in diffs.groupby(level="experiment"):
        for metric in numeric:
            stats.append(dict(experiment=exp, metric=metric, **inference(part[metric])))
    stats = pd.DataFrame(stats)
    mask = stats.experiment.str.startswith("runs_paper") & stats.metric.eq("final_score")
    p = stats[mask].exact_p.sort_values()
    stats.loc[p.index,"holm_primary"] = (p * np.arange(len(p),0,-1)).cummax().clip(upper=1)
    stats.to_csv(OUT/"paired_inference.csv", index=False)
    interactions = []
    for exp, part in diffs.groupby(level="experiment"):
        if "noise" in exp or "tuned" in exp:
            base = "runs_paper_" + runs.loc[runs.experiment.eq(exp),"game"].iloc[0]
            changes = part.droplevel("experiment")-diffs.loc[base]
            for metric in ["final_score","late_mean","final_bias","late_bias","drawdown"]:
                interactions.append(dict(experiment=exp, baseline=base, metric=metric, **inference(changes[metric])))
    pd.DataFrame(interactions).to_csv(OUT/"interactions.csv", index=False)
    keys = ["run_id","step"]
    raw = pd.concat(curves).set_index(keys).sort_index()
    existing = pd.read_csv(ROOT/"claim_c/results/data/evaluations.csv").set_index(keys).sort_index()
    assert raw.index.is_unique and raw.index.equals(existing.index)
    assert np.allclose(raw, existing[raw.columns])
    print(f"{len(inv)} runs, {len(raw)} evaluation records, {len(diffs)} seed pairs.")


if __name__ == "__main__":
    main()
