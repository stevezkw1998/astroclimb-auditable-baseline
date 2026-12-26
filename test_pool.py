import math
import unittest

import pool

VALID_VIEWS = [[25, 25, 25, 25] for _ in range(6)]


class CombineTests(unittest.TestCase):
    def test_valid_it_geometric_pool_and_fusion(self):
        result = pool.combine([0.4, 0.3, 0.2, 0.1], VALID_VIEWS, "IT")
        self.assertFalse(result["fallback"])
        self.assertEqual(result["m7_raw"], [0.4, 0.3, 0.2, 0.1])
        self.assertEqual(result["m7_masked"], result["m7_raw"])
        self.assertEqual(result["luna"], [0.25] * 4)
        self.assertEqual(result["fused"], [0.325, 0.275, 0.225, 0.175])

    def test_ii_masks_m7_and_pooled_output_before_fusion(self):
        views = [[50, 20, 20, 10] for _ in range(6)]
        result = pool.combine([0.5, 0.2, 0.2, 0.1], views, "II")
        self.assertEqual(result["m7_raw"], [0.5, 0.2, 0.2, 0.1])
        self.assertEqual(result["m7_masked"], [0.0, 0.4, 0.4, 0.2])
        for actual, expected in zip(result["luna"], [0.0, 0.4, 0.4, 0.2]):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(result["fused"], [0.0, 0.4, 0.4, 0.2]):
            self.assertAlmostEqual(actual, expected)

    def test_null_view_falls_back(self):
        views = list(VALID_VIEWS)
        views[2] = None
        result = pool.combine([0.2, 0.3, 0.1, 0.4], views, "TT")
        self.assertTrue(result["fallback"])
        self.assertIsNone(result["luna"])
        for actual, expected in zip(result["fused"], [0.0, 0.375, 0.125, 0.5]):
            self.assertAlmostEqual(actual, expected)

    def test_malformed_views_fall_back(self):
        for bad in (
            [25, 25, 25],
            [25, 25, 25, True],
            [25, 25, 25, 24],
            [25, -1, 25, 51],
        ):
            views = list(VALID_VIEWS)
            views[0] = bad
            with self.subTest(bad=bad):
                self.assertTrue(pool.combine([0.25] * 4, views, "IT")["fallback"])

    def test_wrong_slot_count_is_rejected(self):
        with self.assertRaises(ValueError):
            pool.combine([0.25] * 4, VALID_VIEWS[:5], "IT")

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            pool.combine([0.25] * 4, VALID_VIEWS, "XX")
        with self.assertRaises(ValueError):
            pool.combine([0.25] * 4, VALID_VIEWS, [])
        with self.assertRaises(ValueError):
            pool.combine([1.0, 0.0, 0.0, 0.0], VALID_VIEWS, "II")

    def test_tt_masks_luna_and_fuses_masked_outputs(self):
        result = pool.combine([0.1, 0.2, 0.3, 0.4], [[10, 30, 20, 40]] * 6, "TT")
        self.assertEqual(result["luna"][0], 0.0)
        self.assertAlmostEqual(sum(result["luna"]), 1.0)
        self.assertEqual(result["fused"][0], 0.0)

    def test_m7_validation(self):
        for bad in ([0.2, 0.2, 0.2, 0.2], [0.5, -0.1, 0.3, 0.3], [True, 0, 0, 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool.combine(bad, VALID_VIEWS, "IT")

    def test_geometric_mean_magnitudes(self):
        a, b = [64, 16, 16, 4], [4, 16, 16, 64]
        pooled = pool.combine([0.25] * 4, [a, b] * 3, "IT")["luna"]
        for p in pooled:
            self.assertAlmostEqual(p, 0.25)

    def test_invalid_probabilities_and_oversized_integer(self):
        for value in (math.nan, math.inf, -1, 10**500):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pool.combine([value, 0, 0, 1], VALID_VIEWS, "IT")
        invalid = [[10**500, 0, 0, 0]] + VALID_VIEWS[1:]
        self.assertTrue(pool.combine([0.25] * 4, invalid, "IT")["fallback"])

    def test_zero_percentages_use_floor_and_remain_finite(self):
        views = [[100, 0, 0, 0] for _ in range(6)]
        result = pool.combine([0.25] * 4, views, "IT")
        self.assertFalse(result["fallback"])
        self.assertTrue(all(math.isfinite(value) for value in result["luna"]))
        self.assertAlmostEqual(sum(result["luna"]), 1.0)
        self.assertGreater(result["luna"][1], 0.0)

    def test_view_order_does_not_change_geometric_pool(self):
        views = [
            [1, 2, 30, 67],
            [5, 15, 35, 45],
            [10, 20, 30, 40],
            [40, 30, 20, 10],
            [67, 30, 2, 1],
            [45, 35, 15, 5],
        ]
        forward = pool.combine([0.25] * 4, views, "IT")["luna"]
        reverse = pool.combine([0.25] * 4, list(reversed(views)), "IT")["luna"]
        self.assertEqual(forward, reverse)


if __name__ == "__main__":
    unittest.main()
