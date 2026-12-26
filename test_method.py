"""Structural checks for the public forward pass on artificial inputs."""

import unittest

import torch

from method import MethodPreview, example


class PreviewTests(unittest.TestCase):
    def test_three_heads(self):
        result = example()
        self.assertEqual(tuple(result["type_logits"].shape), (2, 6))
        self.assertEqual(tuple(result["sensor_logits"].shape), (2, 8))
        onset = result["onset_fraction"]
        self.assertEqual(tuple(onset.shape), (2,))
        self.assertTrue(((onset >= 0) & (onset <= 1)).all())
        self.assertTrue(all(torch.isfinite(x).all() for x in result.values()))

    def test_descriptor_order(self):
        model = MethodPreview(torch.rand(6, 5)).eval()
        x = torch.randn(1, 19, 8)
        with torch.no_grad():
            before = model(x)
            model.attributes.copy_(model.attributes.flip(0))
            after = model(x)
        s = before["prototype_similarity"]
        self.assertTrue((s.abs() <= 1.00001).all())
        torch.testing.assert_close(s.flip(-1), after["prototype_similarity"])
        torch.testing.assert_close(before["sensor_logits"], after["sensor_logits"])
        torch.testing.assert_close(before["onset_fraction"], after["onset_fraction"])

    def test_shape_guard(self):
        model = MethodPreview(torch.rand(6, 5))
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 32, 7))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 8))


if __name__ == "__main__":
    unittest.main()
