"""Local checks with explicit or analytical expected results, no checkpoint."""
import unittest
import math
import numpy as np
from clip import CLIP
from image_encoder import ImageEncoder, MultiHeadAttention, TransformerBlock
from text_encoder import TextEncoder
from preprocess_text import PreprocessText


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.m = CLIP.__new__(CLIP)
        self.m.weights = {"logit_scale": 0.}
        self.rng = np.random.default_rng(42)

    def test_patches_all_positions_and_channels(self):
        x = np.arange(2*3*224*224).reshape(2,3,224,224)
        y = ImageEncoder.__new__(ImageEncoder).patchify(x)
        self.assertEqual(y.shape, (2,49,3072))
        for i in range(7):
            for j in range(7):
                np.testing.assert_array_equal(y[:, 7*i+j], x[:,:,32*i:32*i+32,32*j:32*j+32].reshape(2,-1))

    def attention(self):
        return MultiHeadAttention({"a.in_proj_weight":np.tile(np.eye(4),(3,1)), "a.in_proj_bias": np.zeros(12),
                                   "a.out_proj.weight": np.eye(4), "a.out_proj.bias":np.zeros(4)}, "a", 2)

    def test_heads(self):
        x = np.arange(24).reshape(2,3,4)
        expected = np.stack([x[:,:,:2], x[:,:,2:]], axis=1)
        np.testing.assert_array_equal(self.attention().split_heads(x), expected)

    def test_attention_manual(self):
        x = self.rng.normal(size=(2,3,4))
        for causal in [True, False]:
            expected = np.empty_like(x)
            for b in range(2):
                for i in range(3):
                    for h in [0,2]:
                        v = x[b, :i+1 if causal else 3, h:h+2]
                        w = np.exp(v @ x[b,i,h:h+2] / np.sqrt(2))
                        expected[b,i,h:h+2] = np.average(v, weights=w, axis=0)
            np.testing.assert_allclose(self.attention()(x, causal), expected, atol=1e-12)

    def test_causal_isolation(self):
        x = self.rng.normal(size=(1,6,4))
        changed = x.copy()
        changed[:,3:] += 10
        a = self.attention()
        np.testing.assert_allclose(a(x,True)[:,:3], a(changed,True)[:,:3])
        self.assertFalse(np.allclose(a(x)[:,:3], a(changed)[:,:3]))

    def test_large_logits(self):
        x = np.ones((2,3,4))*1e4
        with np.errstate(over="raise"):
            np.testing.assert_allclose(self.attention()(x), x)

    def test_residuals(self):
        block = TransformerBlock.__new__(TransformerBlock)
        block.norm1 = block.norm2 = lambda x:x
        block.attention = lambda x, causal: x*2
        block.fc1_weight = block.fc2_weight = np.eye(4)
        block.fc1_bias = block.fc2_bias = np.zeros(4)
        block.gelu = lambda x:x
        x = self.rng.normal(size=(1,2,4))
        np.testing.assert_allclose(block(x), 6*x)

    def test_text_first_eot(self):
        enc = TextEncoder.__new__(TextEncoder)
        enc.embed = lambda t:np.array([[[1.,0.],[0.,2.],[2.,1.]],[[0.,3.],[1.,0.],[1.,1.]]])
        enc.blocks = []
        enc.post_norm = lambda x:x
        enc.projection = np.array([[1.,0.],[3.,4.]])
        y = enc(np.array([[49407,7,49407],[49406,49407,0]]))
        np.testing.assert_allclose(y, [[1,0],[1,0]])

    def test_text_projection_direction(self):
        enc = TextEncoder.__new__(TextEncoder)
        enc.embed = lambda t:np.array([[[0.,1.]]])
        enc.blocks = []
        enc.post_norm = lambda x:x
        enc.projection = np.array([[1.,0.],[3.,4.]])
        np.testing.assert_allclose(enc(np.array([[49407]])), [[.6,.8]])

    def test_token_truncation(self):
        tokens = PreprocessText([])(["", "a "*100])
        self.assertEqual(tokens.shape, (2,77))
        self.assertEqual(tokens[1,-1],49407)
        self.assertEqual(tokens[0,1],49407)
        self.assertFalse(tokens[0,2:].any())

    def test_zero_cls(self):
        enc = ImageEncoder.__new__(ImageEncoder)
        enc.embed = lambda _:np.zeros((2,50,4))
        enc.pre_norm = enc.post_norm = lambda x:x
        enc.blocks = []
        enc.projection = np.ones((4,2))
        np.testing.assert_array_equal(enc(None), np.zeros((2,2)))

    def test_rectangular_similarity(self):
        np.testing.assert_array_equal(self.m.similarity(np.eye(2),np.array([[1,0],[0,1],[-1,0]])),
                                      [[1,0,-1],[0,1,0]])

    def test_stable_ties(self):
        np.testing.assert_array_equal(self.m.rank([-.2,.6,.6,0]), [1,2,3,0])

    def test_loss_one(self):
        self.assertEqual(self.m.contrastive_loss(np.eye(1),np.eye(1)),0)

    def test_loss_uniform(self):
        x = np.ones((5,1))
        self.assertAlmostEqual(self.m.contrastive_loss(x,x), math.log(5))

    def test_loss_asymmetric(self):
        I = np.eye(3)
        T = np.array([[1.,0,0],[.8,.6,0],[0.,1,0]])
        s = I @ T.T
        losses = [-np.log(np.exp(row[i])/np.exp(row).sum()) for mat in (s,s.T)
                  for i,row in enumerate(mat)]
        self.assertAlmostEqual(self.m.contrastive_loss(I,T), np.mean(losses))

    def test_loss_extreme_scale(self):
        self.m.weights["logit_scale"] = math.log(1000)
        with np.errstate(over="raise"):
            self.assertAlmostEqual(self.m.contrastive_loss(np.eye(2),np.eye(2)[::-1]),1000)
