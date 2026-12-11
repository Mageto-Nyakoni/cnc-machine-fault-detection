import unittest

import numpy as np

from utils import anomaly_features, data_loader_utils


class PipelineIntegrationTests(unittest.TestCase):
    def test_extractors_coexist_without_losing_metadata_or_features(self):
        window = np.random.default_rng(42).normal(size=(4096, 3))
        anomaly = anomaly_features.extract_window_features(window, 'M01_Aug_2019_OP00_000.h5')
        classification = data_loader_utils.extract_window_features(window, fs=2000)
        self.assertEqual(anomaly.pop('filename'), 'M01_Aug_2019_OP00_000.h5')
        self.assertEqual(len(classification), 100)
        self.assertEqual(set(anomaly), set(classification))
        np.testing.assert_allclose(
            [anomaly[name] for name in classification],
            list(classification.values()), rtol=1e-12, atol=1e-12,
        )


if __name__ == '__main__':
    unittest.main()
