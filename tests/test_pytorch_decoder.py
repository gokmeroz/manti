"""Check the frozen vocabulary, Step 31 decoder and reproducible CPU gradients."""

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

from training.model.config import prototype

# CI can verify configuration without installing PyTorch. A broken install
# must still fail, so skip only when the package itself is absent.
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import test_decoder as scalar
    from training.model.decoder import Decoder


class ConfigTests(unittest.TestCase):
    def test_frozen_vocabulary(self):
        """Check both special IDs and the exact file chosen in Step 30."""
        root = Path(__file__).resolve().parents[1]
        record = root / "benchmarks/results/2026-12-25_step30_tokenizer.json"
        frozen = json.loads(record.read_text())["tokenizer"]
        data = (root / frozen["path"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), frozen["sha256"])
        vocab = json.loads(data)["model"]["vocab"]
        cfg = prototype()
        self.assertEqual(set(vocab.values()), set(range(cfg.vocab_size)))
        self.assertEqual((cfg.bos_token_id, cfg.eos_token_id),
                         (vocab["<|bos|>"], vocab["<|eos|>"]))

    def test_formula(self):
        """Lock the prototype dimensions independently of the framework."""
        c = prototype()
        self.assertEqual((c.vocab_size, c.hidden_size, c.num_hidden_layers,
                          c.num_attention_heads, c.num_key_value_heads,
                          c.head_dim, c.intermediate_size, c.max_position_embeddings),
                         (4096, 384, 8, 6, 2, 64, 1280, 256))
        self.assertEqual(c.parameter_count(), 16_521_600)

    def test_invalid_config(self):
        """Reject uneven GQA groups, broken pairs and invalid scalar settings."""
        for field, value in (("hidden_size", 378), ("num_key_value_heads", 4),
                             ("num_attention_heads", 0), ("bos_token_id", 1),
                             ("eos_token_id", 4096), ("rms_norm_eps", 0),
                             ("rope_theta", float("nan")), ("num_hidden_layers", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(prototype(), **{field: value})


@unittest.skipUnless(HAS_TORCH, "install training/requirements-model.txt")
class DecoderTests(unittest.TestCase):
    def setUp(self):
        """Use two KV groups so swapping shared heads affects the reference."""
        self.tiny = replace(prototype(), vocab_size=16, hidden_size=16,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, intermediate_size=24,
                            max_position_embeddings=4)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(31)

    def test_full_prototype(self):
        """Check every unique tensor and a maximum-length FP32 forward pass."""
        cfg = prototype()
        model = Decoder(cfg)
        self.assertIs(model.lm_head.weight, model.embedding.weight)
        self.assertEqual(sum(p.numel() for p in model.parameters()), cfg.parameter_count())
        shapes = {"embedding.weight": (4096, 384), "norm.weight": (384,)}
        for i in range(8):
            for name, shape in {
                "attention_norm": (384,), "ffn_norm": (384,),
                "q": (384, 384), "o": (384, 384), "k": (128, 384), "v": (128, 384),
                "gate": (1280, 384), "up": (1280, 384), "down": (384, 1280),
            }.items():
                shapes[f"layers.{i}.{name}.weight"] = shape
        self.assertEqual({n: tuple(p.shape) for n, p in model.named_parameters()}, shapes)
        with torch.no_grad():
            logits = model(torch.arange(256).unsqueeze(0))
        self.assertEqual(logits.shape, (1, 256, 4096))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logits).all())

    def test_scalar_reference(self):
        """Give the independent Python decoder the same row-major FP32 weights."""
        model = Decoder(self.tiny)
        cfg = self.tiny

        def weights(module):
            """Copy values into the existing scalar fixture's owned arrays."""
            return scalar.attention.floats(module.weight.detach().flatten().tolist())

        blocks = (scalar.Block * len(model.layers))()
        for i, layer in enumerate(model.layers):
            attn = scalar.attention.Layer(16, 4, 2, 10000, weights(layer.q),
                                          weights(layer.k), weights(layer.v), weights(layer.o))
            ffn = scalar.swiglu.Layer(16, 24, weights(layer.gate), weights(layer.up),
                                     weights(layer.down))
            blocks[i] = scalar.Block(weights(layer.attention_norm), attn,
                                     weights(layer.ffn_norm), ffn)
        reference = scalar.Decoder(16, 16, 2, 4, 1e-5, weights(model.embedding),
                                   weights(model.norm), blocks)
        ids = [cfg.bos_token_id, 4, 7, 15]
        expected = torch.tensor(scalar.reference(reference, ids))
        actual = model(torch.tensor([ids])).flatten()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_causal_batch(self):
        """A different suffix or batch neighbor cannot change earlier scores."""
        model = Decoder(self.tiny)
        ids = torch.tensor([[0, 4, 7, 1], [0, 4, 9, 5]])
        scores = model(ids)
        self.assertEqual(scores.shape, (2, 4, 16))
        torch.testing.assert_close(scores[0, :2], scores[1, :2], atol=0, rtol=0)
        self.assertFalse(torch.equal(scores[0, 2:], scores[1, 2:]))
        torch.testing.assert_close(scores[:1, :2], model(ids[:1, :2]))

    def test_bad_inputs(self):
        """Reject invalid dimensions, excess context and out-of-range IDs."""
        model = Decoder(self.tiny)
        for shape in [(4,), (0, 3), (1, 0), (1, 5)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model(torch.zeros(shape, dtype=torch.long))
        for token in (-1, 16):
            with self.assertRaises(IndexError):
                model(torch.tensor([[token]]))

    def test_repeatable_backward(self):
        """Repeat next-token loss and every gradient without updating weights."""
        def run():
            """Recreate the model from the same CPU seed for each run."""
            torch.random.default_generator.manual_seed(31)
            model = Decoder(self.tiny)
            ids = torch.tensor([[0, 4, 7, 1], [0, 5, 3, 1]])
            logits = model(ids[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:])
            loss.backward()
            results = [logits.detach(), loss.detach()]
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(parameter.grad.abs().sum() > 0, name)
                results.append(parameter.grad)
            return results

        for first, second in zip(run(), run(), strict=True):
            self.assertTrue(torch.isfinite(first).all())
            torch.testing.assert_close(first, second, atol=0, rtol=0)
