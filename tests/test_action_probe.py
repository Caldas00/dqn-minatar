"""Snapshot, counterfactual pairing and durable restart checks for the Asterix probe."""
import gzip
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claim_c"))
import action_probe as probe


def snapshot():
    env, _ = probe.make_env("asterix", 555, SimpleNamespace(sticky=.1, no_ramping=False, full_actions=True))
    for a in [1, 1, 3, 2]:
        env.act(a)
    return env, pickle.dumps(env, protocol=5)


def trace(env):
    result = []
    for a in [1, 4, 3, 2] * 16:
        reward, terminal = env.act(a)
        result.append((env.state().tobytes(), reward, terminal, env.last_action))
        if terminal:
            break
    return result


def test_snapshot_and_future_rng():
    original, data = snapshot()
    copy = pickle.loads(data)
    assert copy.random is copy.env.random
    assert trace(copy) == trace(original)
    a, b, c = [probe.restore(data, seed) for seed in (62, 62, 63)]
    for env in (a, b, c):
        assert env.random is env.env.random
        assert env.last_action == pickle.loads(data).last_action
        fields = vars(env.env).copy()
        fields.pop("random")
        saved = vars(pickle.loads(data).env).copy()
        saved.pop("random")
        assert pickle.dumps(fields) == pickle.dumps(saved)
    assert trace(a) == trace(b)
    assert trace(probe.restore(data, 62)) != trace(c)


@torch.inference_mode()
def test_common_first_action_and_return():
    probe.configure("cpu")
    net = probe.models(0, "cpu")[0]
    _, data = snapshot()
    futures = [42, 57]
    paired = probe.branches(data, [1, 4], futures, net, "cpu", cap=100)
    same = probe.branches(data, [1, 1], futures, net, "cpu", cap=100)
    assert same == paired[:2]
    for row in paired:
        env = probe.restore(data, row["seed"])
        for i, (action, reward) in enumerate(zip(row["actions"], row["rewards"])):
            expected = row["first"] if i == 0 else int(probe.scores(net, [env], "cpu")[0].argmax())
            assert action == expected
            r, done = env.act(action)
            assert r == reward
            if done:
                assert i + 1 == len(row["actions"])
        assert row["terminal"] == done
        assert done or len(row["actions"]) == 100
        assert row["discounted"] == pytest.approx(np.dot(.99 ** np.arange(len(row["rewards"])), row["rewards"]))


def test_interruption_and_resume(tmp_path, monkeypatch):
    real_measure = probe.measure
    def interrupted(nets, key, reps, device):
        if key[2] == 1:
            raise InterruptedError()
        return real_measure(nets, key, reps, device)
    job = (tmp_path, 0, "cpu", probe.BENCH_ROOT, 1, 1)
    monkeypatch.setattr(probe, "measure", interrupted)
    with pytest.raises(InterruptedError):
        probe.worker(job)
    first = probe.record_path(tmp_path, 0, 0, 0)
    old = first.stat().st_mtime_ns
    monkeypatch.setattr(probe, "measure", real_measure)
    assert probe.worker(job)["states"] == 2
    assert first.stat().st_mtime_ns == old
    with torch.inference_mode():
        expected = real_measure(probe.models(0, "cpu"), (probe.BENCH_ROOT, 0, 1, 0), 1, "cpu")
    resumed = json.loads(gzip.decompress(probe.record_path(tmp_path, 0, 1, 0).read_bytes()))
    assert resumed == json.loads(json.dumps(expected))
