"""Cheap source-level regression probes. Runs without a ROM, GPU, or training."""
import ast
from pathlib import Path
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

SRC = Path(__file__).resolve().parents[1] / "src"


def definitions(filename, names, **bindings):
    # Load the repository definitions verbatim without importing its emulator dependencies.
    path = SRC / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {"np": np, **bindings}
    exec(compile(tree, str(path), "exec"), scope)
    return scope


atari_replay = definitions("atari_replay.py", {"FrameReplay"}, FRAME_SHAPE=(1, 1), STACK_SIZE=4)
atari_eval = definitions("atari_eval.py", {"discounted_returns"})
ale = definitions("dqn.py", {"td_target"}, torch=torch)
mini = definitions("dqn_minatar.py", {"Replay"})


class FirstIndex:
    def integers(self, low, high, size):
        return np.full(size, low)


class Boundaries(unittest.TestCase):
    def test_life_and_game_returns(self):
        returns = atari_eval["discounted_returns"]
        np.testing.assert_allclose(returns([1, 2, 4], [False, True, False], .5, True), [2, 2, 4])
        np.testing.assert_allclose(returns([1, 2, 4], [False, True, False], .5, False), [3, 4, 4])

    def test_minatar_stores_pre_reset_successor(self):
        buf = mini["Replay"](4, (1, 1, 1))
        buf.add(1, 0, 3, 7, 0)
        buf.add(99, 0, 0, 100, 1)
        _, _, _, successor, mask = buf.sample(1, FirstIndex())
        self.assertEqual((int(successor.item()), int(mask.item())), (7, 0))

    def test_atari_truncation_bootstraps_from_final_observation(self):
        buf = atari_replay["FrameReplay"](8)
        def frame(value):
            return np.full((1, 1), value, dtype=np.uint8)

        # The first transition truncates after observing frame 7. The next episode starts at 99.
        buf.add(frame(1), 0, 3, frame(7), truncated=True)
        buf.add(frame(99), 0, 0, frame(100))
        _, _, _, successor, mask = buf.sample(1, FirstIndex())
        self.assertEqual(mask.item(), 0)
        self.assertEqual(successor[0, -1, 0, 0], 7)

    def test_atari_stack_after_wrap(self):
        buf = atari_replay["FrameReplay"](8)
        for i in range(15):
            next_frame = np.full((1, 1), i + 1, dtype=np.uint8)
            buf.add(next_frame - 1, 0, 1, next_frame, terminated=i == 11)
        states = buf.transitions([7, 10, 12, 13])[0][:, :, 0, 0]
        np.testing.assert_equal(states, [[4, 5, 6, 7], [7, 8, 9, 10], [0, 0, 0, 12], [0, 0, 12, 13]])

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_different_argmax_and_terminal(self):
        q = torch.tensor([[4., 1.], [4., 1.]], requires_grad=True)
        target = torch.tensor([[2., 6.], [2., 6.]], requires_grad=True)
        for algo, expected in [("dqn", [4., 1.]), ("double", [2., 1.])]:
            with torch.no_grad():
                y = ale["td_target"](algo, q, target, torch.ones(2), torch.tensor([0., 1.]), .5)
            self.assertFalse(y.requires_grad)
            torch.testing.assert_close(y, torch.tensor(expected))


if __name__ == "__main__":
    unittest.main(verbosity=2)
