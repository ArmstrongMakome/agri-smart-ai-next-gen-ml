from io import BytesIO
import unittest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.app import create_app
from backend.domain import CLASS_IDS, MAX_BYTES, InvalidImage, classify_scores, prepare_image


def image_bytes(colour=(85, 140, 70), size=(300, 400), fmt="JPEG"):
    buf = BytesIO()
    Image.new("RGB", size, colour).save(buf, format=fmt)
    return buf.getvalue()


class FakeRuntime:
    """Contract fixture only; never used by the application or for disease claims."""
    ready, version = True, "test-fixture-only"
    scores = [.05, .82, .08, .05]
    def predict(self, pixels):
        assert pixels.shape == (224, 224, 3)
        assert pixels.dtype == np.float32
        return self.scores


class ImageContractTests(unittest.TestCase):
    def test_raw_pixels_match_model_contract(self):
        result = prepare_image(image_bytes(fmt="PNG"))
        self.assertTrue(result.quality_ok)
        self.assertEqual(result.pixels.shape, (224, 224, 3))
        np.testing.assert_array_equal(result.pixels[0, 0], [85, 140, 70])

    def test_invalid_bytes_are_rejected(self):
        for content in [b"", b"not an image", b"<svg/>" , b"x" * (MAX_BYTES + 1)]:
            with self.subTest(length=len(content)), self.assertRaises(InvalidImage):
                prepare_image(content)

    def test_retake_for_small_dark_and_overexposed(self):
        for raw in [image_bytes(size=(100, 100)), image_bytes((0, 0, 0)), image_bytes((255, 255, 255))]:
            self.assertFalse(prepare_image(raw).quality_ok)

    def test_exif_orientation_is_applied(self):
        output = BytesIO()
        im = Image.new("RGB", (300, 400), (85, 140, 70))
        exif = Image.Exif()
        exif[274] = 6
        im.save(output, "JPEG", exif=exif)
        prepared = prepare_image(output.getvalue())
        self.assertEqual((prepared.width, prepared.height), (400, 300))

    def test_animated_images_are_rejected(self):
        output = BytesIO()
        Image.new("RGB", (300, 300), "green").save(output, "PNG", save_all=True, append_images=[Image.new("RGB", (300, 300), "red")])
        with self.assertRaises(InvalidImage):
            prepare_image(output.getvalue())


class ResultContractTests(unittest.TestCase):
    def test_confident_class_mapping(self):
        r = classify_scores([.05, .82, .08, .05], "test")
        self.assertEqual(r["condition"], "common_rust")
        self.assertEqual(list(r["scores"]), list(CLASS_IDS))

    def test_uncertain_never_returns_disease_label(self):
        r = classify_scores([.3, .3, .2, .2], "test")
        self.assertEqual(r["status"], "uncertain")
        self.assertIsNone(r["condition"])

    def test_invalid_model_outputs_are_rejected(self):
        for scores in [[1, 0], [np.nan, 0, 0, 0], [-.1, .9, .1, .1], [.5, .5, .5, .5], [2, -1, 0, 0]]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                classify_scores(scores, "test")


class ApiTests(unittest.TestCase):
    def test_service_without_model_is_honest(self):
        class Empty:
            ready, version = False, None
        with TestClient(create_app(Empty())) as client:
            health = client.get("/api/health")
            self.assertFalse(health.json()["model_ready"])
            self.assertEqual(health.headers["cache-control"], "no-store")
            r = client.post("/api/predict", content=image_bytes(), headers={"Content-Type": "image/jpeg", "X-Maize-Confirmed": "true"})
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("condition", r.json())

    def test_prediction_and_quality_handling(self):
        with TestClient(create_app(FakeRuntime())) as client:
            headers = {"Content-Type": "image/jpeg", "X-Maize-Confirmed": "true"}
            good = client.post("/api/predict", content=image_bytes(), headers=headers)
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.json()["condition"], "common_rust")
            small = client.post("/api/predict", content=image_bytes(size=(100, 100)), headers=headers)
            self.assertEqual(small.json()["status"], "retake")
            self.assertIsNone(small.json()["condition"])
            bad = client.post("/api/predict", content=b"not an image", headers=headers)
            self.assertEqual(bad.status_code, 422)

    def test_missing_crop_confirmation_and_wrong_content_type(self):
        with TestClient(create_app(FakeRuntime())) as client:
            self.assertEqual(client.post("/api/predict", content=image_bytes(), headers={"Content-Type": "image/jpeg"}).status_code, 422)
            self.assertEqual(client.post("/api/predict", content=b"text", headers={"Content-Type": "text/plain", "X-Maize-Confirmed": "true"}).status_code, 415)

    def test_upload_limit(self):
        with TestClient(create_app(FakeRuntime())) as client:
            r = client.post("/api/predict", content=b"x" * (MAX_BYTES+1), headers={"Content-Type": "image/jpeg", "X-Maize-Confirmed": "true"})
            self.assertEqual(r.status_code, 413)

    def test_static_app_served_by_api(self):
        with TestClient(create_app(FakeRuntime())) as client:
            self.assertIn("Your maize.", client.get("/").text)
            self.assertEqual(len(client.get("/conditions.json").json()), 4)


if __name__ == "__main__":
    unittest.main()
