import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.ml_services import encode_vehicle

CAR = {"city": "Lahore", "assembly": "Local", "body": "Sedan", "make": "Honda", "model": "Civic",
       "year": 2012, "engine": 1800, "transmission": "Manual", "fuel": "Petrol",
       "color": "White", "registered": "Lahore", "mileage": 100000}


class ExampleModel:
    def predict(self, frame):
        return [2800000] * len(frame)


class ValuationApiTests(unittest.TestCase):
    def setUp(self):
        listings = pd.DataFrame([{**CAR, "addref": 1, "price": 2800000}])
        columns = list(pd.get_dummies(pd.DataFrame([CAR]), dtype=int).columns)
        self.runtime = patch("backend.main.runtime", return_value=(ExampleModel(), columns, listings))
        self.calibration = patch("backend.main.read_calibration", return_value={"log_radius": 0.1, "coverage_target": 0.9})
        self.runtime.start()
        self.calibration.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.calibration.stop()
        self.runtime.stop()

    def test_prediction_includes_range_and_support(self):
        response = self.client.post("/api/predict", json=CAR)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["predicted_price"], 2800000)
        self.assertLess(result["interval"]["lower"], result["predicted_price"])
        self.assertEqual(result["data_support"]["comparable_count"], 1)

    def test_seller_verdict(self):
        response = self.client.post("/api/evaluate", json={"car": CAR, "asking_price": 4000000})
        self.assertEqual(response.json()["verdict"], "Potentially overpriced")

    def test_mismatched_model_is_rejected(self):
        self.assertEqual(self.client.post("/api/predict", json={**CAR, "model": "Corolla"}).status_code, 400)

    def test_encoding_uses_saved_columns(self):
        columns = ["year", "make_Honda", "make_Toyota"]
        self.assertEqual(encode_vehicle(CAR, columns).iloc[0].tolist(), [2012, 1, 0])


if __name__ == "__main__":
    unittest.main()
