import unittest
import numpy as np
from workbook import demo, features, compare, factors


class TestSignals(unittest.TestCase):
    def test_timing(self):
        price = demo().A
        frame = features(price)
        j = price.index.get_loc(frame.index[0])
        self.assertAlmostEqual(
            frame.future.iloc[0], price.iloc[j + 2] / price.iloc[j + 1] - 1
        )
        metrics, wealth = compare(price)
        self.assertTrue((wealth.iloc[0] == 1).all())
        self.assertTrue(metrics.between(0, 1).all())

    def test_tilts(self):
        weights = factors(demo())[["growth_tilt", "defensive_tilt"]]
        np.testing.assert_allclose(weights.sum(), 1)
        self.assertNotIn("fbmklci", weights.index)
