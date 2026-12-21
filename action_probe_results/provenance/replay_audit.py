"""Replay all stored source and branch action sequences, with no network inference."""
import base64
import gzip
import hashlib
import itertools
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from minatar import Environment

out = Path("action_probe_results")
directory = out / "production"
manifest = json.loads((directory / "manifest.json").read_text())
for name, expected in manifest["hashes"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name

def replay(env, actions, rewards):
    assert actions and len(actions) == len(rewards)
    for i, (a, r) in enumerate(zip(actions, rewards)):
        actual, terminal = env.act(a)
        assert actual == r and (not terminal or i == len(actions) - 1)
    return bool(terminal)

def physical(env):
    hidden = vars(env.env).copy()
    hidden.pop("random")
    return hidden, env.last_action, env.random.get_state()

n = manifest["states_per_source"]
reps = manifest["replicates"]
counts = Counter()
source_totals = Counter()
future_ids = set()
for seed, source, episode in itertools.product(range(6), range(2), range(n)):
    algo = ("dqn", "double")[source]
    path = directory / f"s{seed}_{algo}_{episode:03}.json.gz"
    row = json.loads(gzip.decompress(path.read_bytes()))
    key = [manifest["root"], seed, source, episode]
    assert row["key"] == key
    ids = [int(np.random.SeedSequence([*key, 2, i]).generate_state(1)[0]) for i in range(reps)]
    assert row["futures"] == ids and not future_ids.intersection(ids)
    future_ids.update(ids)
    snap = base64.b64decode(row["snapshot"])
    reference = pickle.loads(snap)
    traj = row["source_episode"]
    env = Environment("asterix", sticky_action_prob=.1, difficulty_ramping=True)
    env.seed(traj["episode_seed"])
    env.reset()
    t = traj["t"]
    if t:
        assert not replay(env, traj["actions"][:t], traj["rewards"][:t])
    seen, last, rng = physical(env)
    saved, saved_last, saved_rng = physical(reference)
    assert seen == saved and last == saved_last
    for actual, expected in zip(rng, saved_rng):
        np.testing.assert_array_equal(actual, expected)
    assert replay(env, traj["actions"][t:], traj["rewards"][t:]) == traj["terminal"]
    assert traj["terminal"] or len(traj["actions"]) == 5000
    assert list(np.argmax(row["q"], axis=1)) == row["proposed"]
    for group in row["branches"]:
        expected = set(itertools.product(row["proposed"], ids))
        assert len(group) == len(expected) and {(r["first"], r["seed"]) for r in group} == expected
        for r in group:
            env = pickle.loads(snap)
            env.seed(r["seed"])
            assert r["actions"][0] == r["first"]
            assert replay(env, r["actions"], r["rewards"]) == r["terminal"]
            length = len(r["actions"])
            assert length <= manifest["cap"] and (r["terminal"] or length == manifest["cap"])
            expected_return = np.dot(manifest["gamma"] ** np.arange(length), r["rewards"])
            np.testing.assert_allclose(expected_return, r["discounted"], rtol=1e-12, atol=1e-12)
            counts["branch_decisions"] += length
            counts["branch_trajectories"] += 1
            counts["cap_hits"] += int(not r["terminal"])
    source_totals[f"{seed}/{algo}"] += 1
    counts["states"] += 1
assert all(v == n for v in source_totals.values())
audit = dict(counts=counts, states_per_seed_and_source=source_totals, unique_future_streams=len(future_ids))
(out / "replay_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit))
