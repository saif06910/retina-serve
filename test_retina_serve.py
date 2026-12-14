from unittest import TestCase

from fastapi.testclient import TestClient

from monitor import drift
from retina_serve import Fixture, MAX_BYTES, create_app, demo_image


class ApiTests(TestCase):
    def setUp(self):
        self.client = TestClient(create_app(Fixture(), 2))
        self.addCleanup(self.client.close)

    def test_cache_preserves_output(self):
        header = {"Content-Type": "image/png"}
        first = self.client.post("/v1/predict", content=demo_image(), headers=header)
        second = self.client.post("/v1/predict", content=demo_image(), headers=header)
        self.assertEqual((first.status_code, first.json()), (200, second.json()))
        counts = self.client.get("/metrics").json()["counts"]
        self.assertEqual((counts["cache_hits"], counts["inferences"]), (1, 1))

    def test_bad_inputs(self):
        self.assertEqual(self.client.post("/v1/predict", content=b"text").status_code, 415)
        header = {"Content-Type": "image/jpeg"}
        self.assertEqual(self.client.post("/v1/predict", content=b"bad", headers=header).status_code, 422)
        self.assertEqual(self.client.post("/v1/predict", content=b"x" * (MAX_BYTES + 1), headers=header).status_code, 413)

    def test_demo_and_health(self):
        self.assertIn("Run synthetic sample", self.client.get("/").text)
        self.assertEqual(self.client.get("/demo-image").headers["content-type"], "image/png")
        self.assertTrue(self.client.get("/health").json()["ready"])

    def test_drift_detects_disjoint_histograms(self):
        ref = {"model_version": "v1", "artifact_id": "a", "score_histogram": [40] + [0] * 9}
        current = {**ref, "score_histogram": [0] * 9 + [40]}
        self.assertEqual(drift(ref, current)["total_variation"], 1.0)
        with self.assertRaises(ValueError):
            drift(ref, {**current, "artifact_id": "b"})
