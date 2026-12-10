import csv
import json
import signal
from collections import defaultdict

import numpy as np
import pytest
import torch

import src.dqn as trainer
from src.atari_env import AtariEnv, preprocess
from src.atari_eval import calibration
from src.atari_logging import atomic_write
from src.atari_replay import FrameReplay
from src.dqn import HistoricalRMSprop, experiment_config, get_args, linear_eps, run_directory, td_target, train


def test_target_equations_and_bootstrap_masks():
    online = torch.tensor([[4.0, 1.0]] * 3, requires_grad=True)
    target = torch.tensor([[2.0, 6.0]] * 2 + [[float("nan"), float("nan")]], requires_grad=True)
    terminal = torch.tensor([False, False, True])
    with torch.no_grad():
        dqn = td_target("dqn", online, target, torch.ones(3), terminal, 0.5)
        double = td_target("double", online, target, torch.ones(3), terminal, 0.5)
    torch.testing.assert_close(dqn, torch.tensor([4.0, 4.0, 1.0]))
    torch.testing.assert_close(double, torch.tensor([2.0, 2.0, 1.0]))
    assert not dqn.requires_grad and not double.requires_grad


def test_shared_minatar_helpers():
    q = torch.tensor([[4.0, 1.0]] * 2)
    target = torch.tensor([[2.0, 6.0]] * 2)
    result = trainer.td_target("double", q, target, torch.ones(2), torch.tensor([0.0, 1.0]), 0.5)
    torch.testing.assert_close(result, torch.tensor([2.0, 1.0]))
    np.testing.assert_array_equal(trainer.discounted_returns([1.0, 2.0], [False, False], 0.5, False), [2.0, 2.0])
    assert callable(trainer.git_commit)


def test_historical_rmsprop():
    weight = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    optimizer = HistoricalRMSprop([weight], 0.00025)
    expected = weight.detach().numpy().copy()
    mean, squared = np.zeros(2), np.zeros(2)
    for gradient in (np.array([0.01, -0.1]), np.array([-0.05, 0.5])):
        weight.grad = torch.from_numpy(gradient)
        optimizer.step()
        mean = 0.95 * mean + 0.05 * gradient
        squared = 0.95 * squared + 0.05 * gradient ** 2
        expected -= 0.00025 * gradient / np.sqrt(squared - mean ** 2 + 0.01)
    np.testing.assert_allclose(weight.detach().numpy(), expected, rtol=0, atol=1e-14)


def test_paper_config_matches_except_for_target_algorithm():
    dqn = get_args(["--algo", "dqn", "--preset", "paper"])
    double = get_args(["--algo", "double", "--preset", "paper"])
    assert experiment_config(dqn) | {"algo": "double"} == experiment_config(double)
    assert dqn.total_steps == 50_000_000
    assert (dqn.buffer_size, dqn.learning_starts, dqn.train_freq, dqn.target_update) == (1_000_000, 50_000, 4, 10_000)
    assert (dqn.eval_every, dqn.eval_episodes, dqn.eval_value_steps, dqn.eval_eps) == (1_000_000, 100, 125_000, 0.05)
    assert linear_eps(dqn, 50_000) == 1
    assert linear_eps(dqn, 550_000) == pytest.approx(0.55)
    assert linear_eps(dqn, 1_050_000) == pytest.approx(0.1)


@pytest.mark.parametrize("capacity", [1, 3, 11])
def test_replay_matches_explicit_stacks_through_wrap(capacity):
    replay = FrameReplay(capacity, frame_shape=(1, 1))
    reference = []
    stack = [0, 0, 0, 1]
    for i in range(60):
        life_lost = i % 7 == 2
        terminated = i % 9 == 4
        truncated = i % 8 == 0
        cut = i % 11 == 5
        successor = [*stack[1:], i + 2]
        replay.add(np.array([[stack[-1]]], dtype=np.uint8), 2, 1, np.array([[i + 2]], dtype=np.uint8),
                   terminated=terminated, truncated=truncated, life_lost=life_lost)
        reference.append((stack, successor, terminated or life_lost))
        if cut:
            replay.end_trajectory()
        if terminated or truncated or cut:
            stack = [0, 0, 0, 100 + i]
        elif life_lost:
            stack = [0, 0, 0, i + 2]
        else:
            stack = successor

        oldest = max(0, i + 1 - capacity)
        states, actions, rewards, next_states, masks = replay.transitions(np.arange(oldest, i + 1))
        expected_states, expected_next, expected_masks = zip(*reference[oldest:])
        np.testing.assert_array_equal(states[:, :, 0, 0], expected_states)
        np.testing.assert_array_equal(next_states[:, :, 0, 0], expected_next)
        np.testing.assert_array_equal(masks, expected_masks)
        assert (actions == 2).all() and (rewards == 1).all()
        if oldest:
            with pytest.raises(IndexError):
                replay.transitions([oldest - 1])


def test_partial_replay_checkpoint_only_includes_populated_frames():
    replay = FrameReplay(100, frame_shape=(2, 2))
    frame = np.ones((2, 2), dtype=np.uint8)
    replay.add(frame, 0, 0, frame)
    saved = replay.state_dict()
    assert saved["arrays"]["frames"].untyped_storage().nbytes() == 4
    restored = FrameReplay.from_state_dict(saved)
    assert restored.capacity == 100
    assert_same(restored.transitions([0]), replay.transitions([0]))


def test_calibration_excludes_unobserved_tail_and_tracks_absolute_error():
    values = [(2, 1, True, 0.5, 0.1), (0, 0, False, 1, -1), (10, 9, True, 2, 1)]
    sums, counts = defaultdict(float), defaultdict(int)
    calibration(values, [1, 2, 4], [False, True, False], False, 0.5, sums, counts)
    assert counts == {"n_states": 3, "n_life_states": 2, "n_game_states": 0}
    assert sums["mean_return_life"] == 4
    assert sums["bias_life"] == -2
    assert sums["mae_life"] == 2
    assert sums["action_agreement"] == 2


def test_preprocess_pools_before_luminance():
    red = np.full((210, 160, 3), [255, 0, 0], dtype=np.uint8)
    green = np.full_like(red, [0, 255, 0])
    assert preprocess(red, green)[0, 0] > max(preprocess(red)[0, 0], preprocess(green)[0, 0])


def test_ale_cap_final_observation_with_partial_repeat():
    env = AtariEnv("ALE/Asterix-v5", 2, 0.0)
    try:
        start, noops = env.reset(seed=0)
        assert start.shape == (4, 84, 84) and start.dtype == np.uint8 and not start[:-1].any()
        end, _, terminal, truncation, _, frames = env.step(0)
        assert (noops, terminal, truncation, frames) == (1, False, True, 1)
        np.testing.assert_array_equal(end[:-1], start[1:])
        np.testing.assert_array_equal(end[-1], preprocess(env.env.ale.getScreenRGB()))
    finally:
        env.close()


def test_ale_sticky_snapshot_across_multiple_resets():
    first = AtariEnv("ALE/Asterix-v5", 65, 0.25)
    second = AtariEnv("ALE/Asterix-v5", 65, 0.25)
    try:
        first.reset(seed=7)
        first.step(4)
        saved = first.snapshot()
        assert isinstance(saved["ale"], bytes)
        np.testing.assert_array_equal(second.restore(saved), first.obs)
        assert second.action_space.sample() == first.action_space.sample()
        for i in range(60):
            one, two = first.step(i % first.action_space.n), second.step(i % second.action_space.n)
            assert one[1:] == two[1:]
            np.testing.assert_array_equal(one[0], two[0])
            if one[2] or one[3]:
                (one_obs, one_noops), (two_obs, two_noops) = first.reset(), second.reset()
                assert one_noops == two_noops
                np.testing.assert_array_equal(one_obs, two_obs)
    finally:
        first.close()
        second.close()


def test_ale_life_loss_and_natural_game_over():
    env = AtariEnv("ALE/Asterix-v5", 108_000, 0.0)
    try:
        env.reset(seed=42)
        life_losses = 0
        for _ in range(1_000):
            obs, _, terminated, truncated, life_lost, _ = env.step(0)
            assert not truncated
            if terminated:
                assert life_lost and life_losses == 2
                break
            if life_lost:
                life_losses += 1
                frames = env.env.ale.getEpisodeFrameNumber()
                restarted = env.restart_history()
                assert env.env.ale.getEpisodeFrameNumber() == frames
                assert not restarted[:-1].any()
                np.testing.assert_array_equal(restarted[-1], obs[-1])
        else:
            pytest.fail("Asterix did not reach natural game over")
    finally:
        env.close()


def test_atomic_checkpoint_keeps_previous_file_on_failed_write(tmp_path):
    path = tmp_path / "ckpt.pt"
    path.write_bytes(b"previous")

    def fail(temporary):
        temporary.write_bytes(b"partial")
        raise OSError("simulated write failure")

    with pytest.raises(OSError, match="simulated"):
        atomic_write(path, fail)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def small_run(path, total, device="cpu", algo="double", *extra):
    return get_args([
        "--algo", algo, "--out", str(path), "--env", "ALE/Asterix-v5", "--device", device,
        "--total-steps", str(total), "--buffer-size", "13", "--learning-starts", "4", "--batch-size", "2",
        "--eps-start", "0.5", "--eps-decay-steps", "16", "--target-update", "8", "--train-max-frames", "52",
        "--eval-max-frames", "15", "--eval-every", "12", "--eval-episodes", "2", "--eval-value-steps", "7",
        "--final-eval-episodes", "2", "--log-every", "4", "--checkpoint-every", "8", *extra,
    ])


def rows(directory, log):
    with (directory / f"{log}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assert_same(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_same(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for one, two in zip(actual, expected):
            assert_same(one, two)
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("algo", ["dqn", "double"])
def test_interrupted_and_uninterrupted_training(tmp_path, device, algo):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    continuous = small_run(tmp_path / "continuous", 32, device, algo)
    paused = small_run(tmp_path / "paused", 16, device, algo)
    assert train(continuous) == train(paused) == 0
    whole, resumed = run_directory(continuous), run_directory(paused)
    # Simulate rows flushed by a process after its last recoverable checkpoint.
    for name in ("train", "episodes", "eval", "eval_episodes"):
        with (resumed / f"{name}.csv").open("ab") as handle:
            handle.write(b"uncommitted,partial")
    with pytest.raises(ValueError, match="Run already exists"):
        train(paused)

    assert train(small_run(tmp_path / "paused", 32, device, algo, "--resume", "--resume-mode", "exact")) == 0
    a, b = [torch.load(path / "ckpt.pt", map_location="cpu", weights_only=False) for path in (whole, resumed)]
    for field in ("online", "target", "optimizer", "rng", "environment", "replay", "best"):
        assert_same(a[field], b[field])
    assert_same(torch.load(resumed / "q_last.pt", map_location="cpu", weights_only=True), b["online"])
    assert_same(torch.load(resumed / "q_best.pt", map_location="cpu", weights_only=True), b["best"]["online"])
    assert a["progress"]["gradient_updates"] == b["progress"]["gradient_updates"] == 7
    assert b["launches"][-1]["environment_resume"] == "exact_snapshot"
    assert a["progress"]["truncated_games"] > 0
    timings = {"decisions_per_second", "frames_per_second", "updates_per_second", "train_seconds", "eval_seconds"}
    for name in ("train", "episodes", "eval", "eval_episodes"):
        expected, actual = rows(whole, name), rows(resumed, name)
        if name.startswith("eval"):
            # A staged endpoint retains its labeled final evaluations.
            actual = [row for row in actual if row["phase"] == "periodic" or row["decisions"] != "16"]
        assert [{k: v for k, v in row.items() if k not in timings} for row in actual] == [
            {k: v for k, v in row.items() if k not in timings} for row in expected]
    assert {(r["phase"], r["policy"]) for r in rows(resumed, "eval")} >= {("final", "paper"), ("final", "greedy")}
    assert train(small_run(tmp_path / "paused", 32, device, algo, "--resume")) == 0
    assert rows(resumed, "eval")[-1]["decisions"] == "32"
    assert len(rows(resumed, "eval")) == len(b["evaluation_history"])


def test_interrupt_during_periodic_evaluation_retries_at_same_step(tmp_path, monkeypatch):
    args = small_run(tmp_path, 16)
    original_evaluate = trainer.evaluate

    def interrupted_eval(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return original_evaluate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "evaluate", interrupted_eval)
        assert train(args) == 128 + signal.SIGINT
    directory = run_directory(args)
    assert json.loads((directory / "status.json").read_text())["decisions"] == 12
    assert not rows(directory, "eval") and not rows(directory, "eval_episodes")
    assert train(small_run(tmp_path, 16, "cpu", "double", "--resume")) == 0
    assert [row["decisions"] for row in rows(directory, "eval") if row["phase"] == "periodic"] == ["12"]


def test_safe_resume_seals_boundary_and_rejects_config_changes(tmp_path):
    initial = small_run(tmp_path, 2)
    assert train(initial) == 0
    directory = run_directory(initial)
    original_logs = (directory / "train.csv").read_bytes()
    with pytest.raises(ValueError, match="batch_size"):
        train(small_run(tmp_path, 4, "cpu", "double", "--resume", "--batch-size", "3"))
    assert original_logs == (directory / "train.csv").read_bytes()

    assert train(small_run(tmp_path, 4, "cpu", "double", "--resume", "--resume-mode", "reset")) == 0
    checkpoint = torch.load(directory / "ckpt.pt", map_location="cpu", weights_only=False)
    replay = FrameReplay.from_state_dict(checkpoint["replay"])
    assert 1 in replay.finals and not replay.terminals[1]
    assert not replay.transitions([2])[0][0, :-1].any()
    assert rows(directory, "episodes")[0]["resume_reset"] == "1"
    assert json.loads((directory / "status.json").read_text())["resume_resets"] == 1
