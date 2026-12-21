import unittest

import torch

from lib.models.seqtrack import MotionModule


class MotionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = MotionModule(history_length=5, motion_delta_type="residual").eval()
        self.boxes = torch.rand(2, 5, 4)

    def test_perfect_compensation(self):
        result = self.model(self.boxes, self.boxes[:, 1:], return_aux=True)
        self.assertEqual(result["motion_bias"].shape, (2, 256))
        self.assertTrue(torch.isfinite(result["motion_bias"]).all())
        self.assertEqual(result["residual_deltas"].count_nonzero().item(), 0)

    def test_identity_transform(self):
        result = self.model(self.boxes, self.boxes[:, :-1], return_aux=True)
        torch.testing.assert_close(result["residual_deltas"], result["raw_deltas"])

    def test_missing_compensation(self):
        with self.assertRaises(ValueError):
            self.model(self.boxes)


if __name__ == "__main__":
    unittest.main()
