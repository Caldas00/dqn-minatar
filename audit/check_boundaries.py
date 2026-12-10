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


def definitions(filename, names):
    # Load the repository definitions verbatim without importing its emulator dependencies.
    path = SRC / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {"np": np}
    exec(compile(tree, str(path), "exec"), scope)
    return scope


ale = definitions("dqn.py", {"FrameReplay", "discounted_returns", "td_target"})
mini = definitions("dqn_minatar.py", {"Replay"})


class FirstIndex:
    def integers(self, low, high, size):
        return np.full(size, low)


class Boundaries(unittest.TestCase):
    def test_life_and_game_returns(self):
        returns = ale["discounted_returns"]
        np.testing.assert_allclose(returns([1, 2, 4], [False, True, False], .5, True), [2, 2, 4])
        np.testing.assert_allclose(returns([1, 2, 4], [False, True, False], .5, False), [3, 4, 4])

    def test_minatar_stores_pre_reset_successor(self):
        buf = mini["Replay"](4, (1, 1, 1))
        buf.add(1, 0, 3, 7, 0)
        buf.add(99, 0, 0, 100, 1)
        _, _, _, successor, mask = buf.sample(1, FirstIndex())
        self.assertEqual((int(successor.item()), int(mask.item())), (7, 0))

    @unittest.expectedFailure
    def test_atari_truncation_bootstraps_from_final_observation(self):
        buf = ale["FrameReplay"](8)
        # The first transition truncates after observing frame 7. The next episode starts at 99.
        buf.add(1, 0, 3, 0, True)
        buf.add(99, 0, 0, 0, True)
        _, _, _, successor, mask = buf.sample(1, FirstIndex())
        self.assertEqual(mask.item(), 0)
        self.assertEqual(successor[0, -1, 0, 0], 7)

    def test_atari_stack_after_wrap(self):
        buf = ale["FrameReplay"](8)
        for i in range(15):
            buf.add(i, 0, 1, 0, i in (0, 12))
        states = buf._stack(np.array([10, 12, 13]))[:, :, 0, 0]
        np.testing.assert_equal(states, [[7, 8, 9, 10], [12]*4, [12, 12, 12, 13]])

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
