"""Separate the course model and the explicitly selected geometry control."""
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from clip import CLIP
from control import LABELS, fixture, pixel_feature, text_feature

ROOT = Path(__file__).resolve().parent


def read_records(path):
    """Resolve trusted, local gallery records relative to their JSON file."""
    rows = json.loads(path.read_text(encoding="utf-8-sig"))["gallery"]
    if not rows:
        raise ValueError("gallery 不能为空")
    records = []
    for row in rows:
        file = (path.parent / row["image"]).resolve()
        if path.parent.resolve() not in file.parents or not file.is_file():
            raise ValueError("图库图片必须位于清单所在目录内")
        text = row["text"]
        if isinstance(text, dict):
            text = " ".join(str(text.get(key, "")) for key in ("caption", "headline"))
        text = text.strip()
        if not text:
            raise ValueError("每条记录需要非空 text 字段")
        records.append((file, text))
    return records


def build_index(model, records, checkpoint, cache):
    """Cache only embeddings. Changes in weights, code, row order or content rebuild the index."""
    h = hashlib.sha256()
    for path in [checkpoint, ROOT / "image_encoder.py", ROOT / "text_encoder.py",
                 ROOT / "preprocess_text.py", ROOT / "preprocess_image.py", ROOT / "clip.py"]:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)
    for path, text in records:
        h.update(hashlib.sha256(path.read_bytes()).digest())
        h.update(hashlib.sha256(text.encode()).digest())
    key = h.hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["key"]) == key:
                return data["images"], data["texts"]
    images = np.concatenate([model.encode_image(file) for file, _ in records])
    # Small text batches bound the peak activation size on a laptop.
    texts = np.concatenate([model.encode_text([t for _, t in records[i:i+8]])
                            for i in range(0, len(records), 8)])
    if images.shape != texts.shape or images.shape != (len(records), 512):
        raise ValueError("编码结果必须为 N × 512")
    cache.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        np.savez(tmp, key=key, images=images, texts=texts)
    os.replace(tmp.name, cache)
    return images, texts


class Gallery:
    def __init__(self, mode="control", path=None):
        self.mode = mode
        if mode == "control":
            self.model = CLIP.__new__(CLIP)  # Only stateless similarity and rank are reused.
            self.records = [(fixture(label), label) for label in LABELS]
            self.images = np.stack([pixel_feature(io.BytesIO(raw)) for raw, _ in self.records])
            self.texts = np.stack([text_feature(label) for label in LABELS])
        elif mode == "clip":
            course = Path(os.environ.get("P5_COURSE", ROOT))
            weights = course / "openclip.npz"
            if not weights.is_file():
                raise FileNotFoundError("CLIP 模式需要原版 openclip.npz，详见 README")
            self.records = read_records(path or course / "demo_data/cases.json")
            self.model = CLIP(weights)
            self.images, self.texts = build_index(self.model, self.records, weights, ROOT / ".cache/index.npz")
        else:
            raise ValueError("模式应为 clip 或 control")

    def search(self, text="", raw=None):
        """Scores always follow gallery order until the final stable ranking."""
        if raw is None:
            query = (self.model.encode_text(text) if self.mode == "clip"
                     else text_feature(text)[None])
            scores = self.model.similarity(self.images, query)[:, 0]
        else:
            stream = io.BytesIO(raw)
            query = (self.model.encode_image(stream) if self.mode == "clip"
                     else pixel_feature(stream)[None])
            scores = self.model.similarity(query, self.texts)[0]
        return [{"id": int(i), "caption": self.records[i][1], "score": float(scores[i])}
                for i in self.model.rank(scores)]
