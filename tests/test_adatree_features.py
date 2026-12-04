"""CPU parity with the frozen chunk4096 spatial support and repair thresholds."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ucm.sparse.prophetkv.adatree import compute_features, decide, route_features


def reference(raw):
    rows = raw[[16, 42]].astype(np.float32).astype(np.float64)
    n = rows.shape[1]
    starts = np.arange(0, n, 64)
    masses = np.add.reduceat(rows, starts, axis=1)
    widths = np.minimum(64, n - starts)
    return rows.sum(1)**2 / (n * (masses**2 / widths).sum(1))


class AdaTreeFeatureTests(unittest.TestCase):
    def test_matches_capture_at_full_and_partial_windows(self):
        rng = np.random.default_rng(42)
        for n in (30, 64, 65, 250, 256):
            raw = rng.random((64, n), dtype=np.float32)
            scores = torch.ones(n)
            actual = compute_features(torch.from_numpy(raw), scores, [0, 4096, 4096+n, 5000])
            np.testing.assert_allclose(actual.numpy(), reference(raw), atol=1e-12, rtol=0)
            self.assertEqual(actual.dtype, torch.float64)

    def test_reduces_only_routing_layers_then_rounds_like_capture(self):
        rng = np.random.default_rng(64)
        local, remote = rng.random((2, 64, 130), dtype=np.float32)
        def reduce(raw):
            self.assertEqual(raw.shape, (2, 130))
            self.assertEqual(raw.dtype, torch.float64)
            return raw + torch.from_numpy(remote[[16, 42]])

        distributed = SimpleNamespace(tensor_model_parallel_all_reduce=reduce)
        with patch.dict('sys.modules', {'vllm.distributed': distributed}):
            features = compute_features(torch.from_numpy(local), torch.ones(130), [0, 4096, 4226, 4400],
                                        tp_group=SimpleNamespace(world_size=2))
        expected = reference((local.astype(np.float64) + remote) / 2)
        np.testing.assert_allclose(features.numpy(), expected, atol=1e-12, rtol=0)

    def test_support_measures_fraction_of_tokens_and_ignores_native_ranking(self):
        raw = torch.ones(64, 150)
        raw[16, :128] = 0  # Only the 22-token final window has mass.
        scores = torch.arange(150, dtype=torch.float32)
        b = [0, 4096, 4246, 4352]
        before = raw.clone()
        for ranking in (scores, scores.flip(0)):
            np.testing.assert_allclose(compute_features(raw, ranking, b), [22/150, 1.], atol=1e-12, rtol=0)
        self.assertTrue(torch.equal(raw, before))

    def test_both_thresholds_inclusive_and_weight_the_early_layer(self):
        cases = [
            (.38, .38, 5), (.38, np.nextafter(.38, 1.), 20),
            (.40, .40, 20), (np.nextafter(.40, 1.), np.nextafter(.40, 1.), 60),
            (.50, .20, 60), (.20, .50, 20),
        ]
        for early, late, percent in cases:
            with self.subTest(early=early, late=late):
                self.assertEqual(route_features(early, late), f'tree-prophetkv-{percent}')
                self.assertEqual(int(decide(torch.tensor([early, late], dtype=torch.float64))), percent)

    def test_invalid_native_inputs_or_receipt_fail(self):
        raw, scores, b = torch.ones(64, 100), torch.ones(100), [0, 4096, 4196, 4400]
        for bad in (raw[:42], raw[:, :99], -raw, raw * float('nan'), raw * float('inf'), raw * 0):
            with self.assertRaises(ValueError):
                compute_features(bad, scores, b)
        for bad in (scores[:99], scores * float('nan'), scores * float('inf')):
            with self.assertRaises(ValueError):
                compute_features(raw, bad, b)
        for bounds in ([], [0, 10, 110], [0, 10, 10, 110, 111], [1, 10, 110, 111], [0, 10., 110, 111]):
            with self.assertRaises(ValueError):
                compute_features(raw, scores, bounds)
        for values in ([float('nan'), .5], [.5, float('inf')], [-.1, .5], [1.01, .5], [.5, 1.01]):
            with self.assertRaises(ValueError):
                decide(torch.tensor(values))
            with self.assertRaises(ValueError):
                route_features(*values)


if __name__ == '__main__':
    unittest.main()
