"""Full-size FP32 forward check against an independent float64 implementation.

No trained parameters are used. SciPy is only needed by this extra numerical
experiment. The course test remains test.py --check.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import json
import numpy as np
from scipy.special import erf, softmax
from image_encoder import ImageEncoder
from text_encoder import TextEncoder
from clip import CLIP


def make_weights(rng):
    """Deterministic, independent weights for all 24 blocks. Never save as a checkpoint."""
    def draw(*dims, gain=1.):
        return rng.standard_normal(dims, dtype=np.float32) * np.float32(gain / np.sqrt(dims[-1]))

    weights = {
        "visual.conv1.weight": draw(768, 3072).reshape(768, 3, 32, 32),
        "visual.class_embedding": draw(768),
        "visual.positional_embedding": draw(50, 768),
        "visual.proj": draw(512, 768).T.copy(),
        "token_embedding.weight": draw(49408, 512),
        "positional_embedding": draw(77, 512),
        "text_projection": draw(512, 512),
        "logit_scale": np.float32(np.log(10.0)),
    }

    def norm(prefix, width):
        weights[prefix + ".weight"] = 1 + draw(width)
        weights[prefix + ".bias"] = draw(width)

    norm("visual.ln_pre", 768)
    norm("visual.ln_post", 768)
    norm("ln_final", 512)
    for prefix, d in [("visual.", 768), ("", 512)]:
        for i in range(12):
            p = f"{prefix}transformer.resblocks.{i}."
            norm(p + "ln_1", d)
            norm(p + "ln_2", d)
            for name, rows, cols in [("attn.in_proj_", 3*d, d), ("attn.out_proj.", d, d),
                                     ("mlp.c_fc.", 4*d, d), ("mlp.c_proj.", d, 4*d)]:
                weights[p + name + "weight"] = draw(rows, cols, gain=0.6)
                weights[p + name + "bias"] = draw(rows)
    return weights


def reference(w, sample, visual):
    """Single-sample oracle. Explicit patch slicing, per-head loops and SciPy functions."""
    def norm(x, name):
        z = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        return z * w[name + ".weight"] + w[name + ".bias"]

    def affine(x, name):
        return (w[name + "weight"] @ x.T).T + w[name + "bias"]

    if visual:
        tiles = np.stack([sample[:, i:i+32, j:j+32] for i in range(0, 224, 32)
                          for j in range(0, 224, 32)]).astype(float)
        patches = np.einsum("nchw,dchw->nd", tiles, w["visual.conv1.weight"], optimize=True)
        x = np.vstack([w["visual.class_embedding"], patches]) + w["visual.positional_embedding"]
        x = norm(x, "visual.ln_pre")
    else:
        # Nothing after the first EOT can influence its causal representation.
        end = np.flatnonzero(sample == 49407)[0] + 1
        x = w["token_embedding.weight"][sample[:end]].astype(float) + w["positional_embedding"][:end]

    for i in range(12):
        p = ("visual." if visual else "") + f"transformer.resblocks.{i}."
        qkv = affine(norm(x, p + "ln_1"), p + "attn.in_proj_")
        columns = []
        for j in range(0, x.shape[1], 64):
            q, k, v = [part[:, j:j+64] for part in np.hsplit(qkv, 3)]
            scores = (q / 8.) @ k.T
            if not visual:
                scores[np.triu_indices(len(x), 1)] = -np.inf
            columns.append(softmax(scores, axis=1) @ v)
        x += affine(np.hstack(columns), p + "attn.out_proj.")
        u = affine(norm(x, p + "ln_2"), p + "mlp.c_fc.")
        x += affine(u * (1 + erf(u / np.sqrt(2.))) / 2, p + "mlp.c_proj.")
    pooled = norm(x[0], "visual.ln_post") if visual else norm(x[-1], "ln_final")
    y = pooled @ w["visual.proj" if visual else "text_projection"]
    return y / np.linalg.norm(y)


def run():
    rng = np.random.default_rng(2026)
    weights = make_weights(rng)
    images = rng.standard_normal((2, 3, 224, 224), dtype=np.float32)
    tokens = np.zeros((2, 77), dtype=np.int64)
    tokens[0, :6] = [49406, 98, 300, 49407, 20, 49407]
    tokens[1] = [49406] + list(range(75)) + [49407]
    result = {"seed": 2026, "weights": "random, untrained", "blocks_per_tower": 12}
    outputs = []
    for cls, batch, name in [(ImageEncoder, images, "image"), (TextEncoder, tokens, "text")]:
        actual = cls(weights)(batch)
        expected = np.stack([reference(weights, x, name == "image") for x in batch])
        diff = abs(actual - expected)
        assert actual.shape == (2, 512) and actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=5e-4)
        result[name] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                        "max_norm_error": float(abs(np.linalg.norm(actual, axis=1) - 1).max())}
        outputs.append(actual)
    model = CLIP.__new__(CLIP)
    model.weights = weights
    result["symmetric_loss"] = model.contrastive_loss(*outputs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
