"""Test tensor checkpoints in isolated temporary directories."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from caeir.utils.checkpoint import read_weights, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "last.pth"
        self.model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))

    def assert_round_trip(self):
        state = read_weights(self.path)
        restored = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
        restored.load_state_dict(state, strict=True)
        for key, value in self.model.state_dict().items():
            self.assertEqual(state[key].device.type, "cpu")
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)

    def test_parameters_and_buffers(self):
        save_checkpoint(self.model, self.path)
        self.assert_round_trip()

    def test_replace_existing_checkpoint(self):
        save_checkpoint(self.model, self.path)
        with torch.no_grad():
            self.model[0].weight.add_(1)
            self.model[1].running_mean.fill_(2)
        save_checkpoint(self.model, self.path)
        self.assert_round_trip()
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_reject_non_tensor_values(self):
        torch.save({"epoch": 3}, self.path)
        with self.assertRaises(ValueError):
            read_weights(self.path)

    def test_strict_load_rejects_missing_parameters(self):
        torch.save({"0.bias": self.model[0].bias.detach()}, self.path)
        with self.assertRaises(RuntimeError):
            self.model.load_state_dict(read_weights(self.path), strict=True)

    def test_partial_write_preserves_previous_file(self):
        def interrupted_write(state, path):
            Path(path).write_bytes(b"partial")
            raise OSError("Interrupted write")

        save_checkpoint(self.model, self.path)
        previous = self.path.read_bytes()
        with patch.object(torch, "save", side_effect=interrupted_write):
            with self.assertRaisesRegex(OSError, "Interrupted write"):
                save_checkpoint(self.model, self.path)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assert_round_trip()

    def test_failed_replace_preserves_previous_file(self):
        save_checkpoint(self.model, self.path)
        previous = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                save_checkpoint(self.model, self.path)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assert_round_trip()


if __name__ == "__main__":
    unittest.main()
