"""A separate, reproducible control experiment on a 4 × 3 factorial gallery.

The seven attributes are measured from pixels or parsed from words. No CLIP
weights, file names or row IDs are used to infer a query's attributes.
"""
import io
import re
import json

import numpy as np
from PIL import Image
from clip import CLIP

COLORS = {"red": (212, 59, 63), "yellow": (242, 178, 40),
          "blue": (45, 106, 204), "green": (23, 151, 104)}
SHAPES = ("circle", "square", "triangle")
WORDS = ("红", "黄", "蓝", "绿", "圆", "方", "三角")
LABELS = [f"{c} {s}" for c in COLORS for s in SHAPES]


def fixture(label, dx=0, dy=0, radius=52, angle=0, shift=0):
    """Analytical binary masks on a fixed coordinate grid, used as test data."""
    color, shape = label.split()
    y, x = np.mgrid[-100:100, -120:120]
    x, y = (x-dx)/radius, (y-dy)/radius
    a = np.deg2rad(angle)
    x, y = x*np.cos(a)+y*np.sin(a), -x*np.sin(a)+y*np.cos(a)
    masks = {"circle": x*x+y*y <= 1, "square": np.maximum(abs(x), abs(y)) <= 1,
             "triangle": (y <= 1) & (2*abs(x) <= y+1)}
    rgb = np.clip(np.array(COLORS[color]) + shift, 0, 255)
    array = np.where(masks[shape][..., None], rgb, [250, 250, 248]).astype("uint8")
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def normalize(vector):
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("请使用红、黄、蓝、绿与圆形、方形、三角形的组合。")
    return vector / length


def text_feature(query):
    terms = re.findall("[a-z]+", query.lower())
    return normalize(np.array([float(en in terms or cn in query)
                               for en, cn in zip([*COLORS, *SHAPES], WORDS)]))


def pixel_feature(stream, method="moment"):
    # A white background and one saturated foreground object are assumed.
    with Image.open(stream) as picture:
        pixels = np.array(picture.convert("RGB"), dtype=float)
    mask = np.ptp(pixels, axis=-1) > 60
    y, x = np.nonzero(mask)
    if len(x) < 25:
        raise ValueError("对照实验需要浅底彩色图形，请使用示例图。")
    rgb = np.median(pixels[mask], axis=0)
    nearest = np.linalg.norm(np.array(list(COLORS.values()))-rgb, axis=1).argmin()
    # Axis-aligned fill ratio is sensitive to rotation. The stress test quantifies it.
    fill = len(x) / ((np.ptp(x)+1)*(np.ptp(y)+1))
    shape = np.argmin(np.abs(np.array([np.pi/4, 1, .5])-fill))
    if method == "moment":
        # Sum of coordinate variances / area. The three constants are analytical
        # values for the disk, square and triangle with base = height.
        moment = (x.var() + y.var()) / len(x)
        shape = np.argmin(np.abs(np.array([1/(2*np.pi), 1/6, 7/36])-moment))
    vector = np.zeros(7)
    vector[[nearest, 4+shape]] = 1
    return normalize(vector)


def experiment():
    """Evaluate every paired query, including the impact of stable ties."""
    model = CLIP.__new__(CLIP)
    texts = np.stack([text_feature(label) for label in LABELS])
    results = {}
    for angle, method in [(a, m) for a in (0, 15, 30, 45) for m in ("box", "moment")]:
        photos = np.stack([pixel_feature(io.BytesIO(fixture(label, dx=9, dy=-7, radius=41,
                                                             shift=8, angle=angle)), method) for label in LABELS])
        for desc, cols in [("both", slice(None)), ("color", slice(0, 4)), ("shape", slice(4, 7))]:
            if (angle or method == "moment") and desc != "both":
                continue
            a, b = [np.stack([normalize(v[cols]) for v in m]) for m in (photos, texts)]
            s = model.similarity(a, b)
            metrics = {}
            for key, matrix in [("i2t", s), ("t2i", s.T)]:
                ranks = [int(np.where(model.rank(row) == i)[0][0]+1) for i, row in enumerate(matrix)]
                metrics[key] = dict(hits1=ranks.count(1), hits3=sum(r <= 3 for r in ranks),
                                    mrr=round(float(np.mean(1/np.array(ranks))), 6),
                                    ties=int(sum(np.count_nonzero(row == row.max()) > 1 for row in matrix)),
                                    ranks=ranks)
            results[f"{desc}_{angle}_{method}"] = metrics
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
