import unittest

import numpy as np

from backend.ml_services import conformal_quantile, evaluate_asking_price, group_contributions, price_interval


class ValuationTests(unittest.TestCase):
    def test_conformal_quantile_and_interval(self):
        radius = conformal_quantile(np.array([90, 100, 110, 120]), np.array([100, 100, 100, 100]), 0.8)
        interval = price_interval(100, radius)
        self.assertLessEqual(interval["lower"], 90)
        self.assertGreaterEqual(interval["upper"], 120)

    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):
            conformal_quantile([0], [1])

    def test_verdicts(self):
        interval = {"lower": 90, "upper": 110}
        self.assertEqual(evaluate_asking_price(120, 100, interval)["verdict"], "Potentially overpriced")
        self.assertEqual(evaluate_asking_price(80, 100, interval)["verdict"], "Potentially underpriced")
        self.assertEqual(evaluate_asking_price(100, 100, interval)["verdict"], "Within estimated range")
        self.assertEqual(evaluate_asking_price(100, 100, None)["verdict"], "Interval unavailable")

    def test_grouped_contributions_preserve_sum(self):
        grouped = group_contributions(["make_Toyota", "make_Honda", "year"], [12, -2, 4])
        self.assertAlmostEqual(sum(item["contribution"] for item in grouped), 14)
        self.assertEqual(next(item["contribution"] for item in grouped if item["feature"] == "make"), 10)


if __name__ == "__main__":
    unittest.main()
