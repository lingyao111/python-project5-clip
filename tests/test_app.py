import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import base64
import numpy as np
from fastapi.testclient import TestClient
from app import app
from control import fixture, experiment
from gallery import build_index, Gallery


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"MODE":"control"}):
            cls.client = TestClient(app)
            cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)

    def test_home(self):
        self.assertIn("图文检索实验室", self.client.get("/").text)
        self.assertEqual(self.client.get("/api/info").json(),dict(mode="control",count=12,dim=7))

    def test_word_and_chart(self):
        r = self.client.post("/api/search",data={"text":"蓝色三角形","k":3}).json()
        self.assertEqual([row["id"] for row in r["items"]],[8,2,5])
        self.assertTrue(base64.b64decode(r["chart"]).startswith(b"\x89PNG"))

    def test_rotated_photo(self):
        raw = fixture("green square",angle=45)
        r = self.client.post("/api/search",files={"photo":("arbitrary.png",raw,"image/png")})
        self.assertEqual(r.json()["items"][0]["caption"], "green square")

    def test_upload_unreadable(self):
        self.assertEqual(self.client.post("/api/search", files={"photo":("x.png",b"bad")}).status_code,422)

    def test_blank(self):
        self.assertEqual(self.client.post("/api/search",data={"text":" "}).status_code,422)

    def test_invalid_k(self):
        self.assertEqual(self.client.post("/api/search",data={"text":"red","k":0}).status_code,422)

    def test_unknown_concept(self):
        self.assertEqual(self.client.post("/api/search",data={"text":"aircraft"}).status_code,422)

    def test_index_bounds(self):
        self.assertEqual(self.client.get("/image/-1").status_code,404)
        self.assertEqual(self.client.get("/image/12").status_code,404)

    def test_no_implicit_fallback(self):
        with patch("gallery.ROOT", Path("does-not-exist")):
            with self.assertRaises(FileNotFoundError):
                Gallery("clip")

    def test_cache_invalidation(self):
        class Counter:
            calls = 0
            def encode_image(self, path):
                self.calls += 1
                return np.ones((1,512))
            def encode_text(self, texts):
                return np.ones((len(texts),512))
        with TemporaryDirectory() as d:
            m = Counter()
            path = Path(d) / "input"
            path.write_bytes(b"test")
            for caption in ("old", "old", "new"):
                build_index(m, [(path,caption)], path, Path(d) / "cache.npz")
            self.assertEqual(m.calls,2)

    def test_reproduce_ablation(self):
        results = experiment()
        self.assertEqual(results["both_45_box"]["t2i"]["hits1"],4)
        self.assertEqual(results["both_45_moment"]["t2i"]["hits1"],12)
