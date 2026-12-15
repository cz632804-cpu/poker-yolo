import unittest
from unittest.mock import Mock

import numpy as np

from src.postprocess import postprocess


def box(card, x, y, score=0.85):
    return dict(card=card, confidence=score, bbox_xyxy=[x, y, x+18, y+32])


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 260, 3), dtype=np.uint8)
        self.image[20:170, 20:120] = 255
        self.image[20:170, 130:230] = 255
        self.top = box("AS", 24, 24)
        self.bottom = box("AS", 98, 134)

    def test_same_card_only(self):
        raw = [self.top, self.bottom, box("AS", 134, 24)]
        review = Mock()
        result = postprocess(self.image, raw, review)
        self.assertEqual(result["predictions"], [raw[0], raw[2]])
        self.assertEqual(len(raw), 3)
        review.assert_not_called()

    def test_adjacent_distinct_cards(self):
        raw = [self.top, box("KS", 208, 134)]
        self.assertEqual(postprocess(self.image, raw, Mock(return_value=[]))["predictions"], raw)

    def test_conflict_requires_confirmation(self):
        raw = [self.top, box("KS", 98, 134)]
        for review in ([], raw, [self.top, box("AS", 98, 134, 0.45)]):
            self.assertEqual(postprocess(self.image, raw, Mock(return_value=review))["predictions"], raw)
        confirmed = Mock(return_value=[self.top, self.bottom])
        self.assertEqual(postprocess(self.image, raw, confirmed)["predictions"], [self.top])

    def test_lone_inverted(self):
        raw = [box("KS", 98, 134)]
        result = postprocess(self.image, raw, Mock(return_value=[self.top, self.bottom]))
        self.assertEqual(result["predictions"], [self.top])
        self.assertEqual(raw[0]["card"], "KS")

    def test_review_failure(self):
        result = postprocess(self.image, [self.bottom], Mock(side_effect=RuntimeError("failed")))
        self.assertEqual(result["predictions"], [self.bottom])
        self.assertEqual(result["decisions"][0]["review_error"], "failed")

    def test_no_contour_no_truncation(self):
        raw = [self.top, self.bottom] * 3
        result = postprocess(self.image * 0, raw, Mock())
        self.assertEqual(result["predictions"], raw)
        self.assertIsNone(result["hand"])

    def test_ambiguous_region(self):
        raw = [self.top, self.bottom, box("KH", 55, 80)]
        self.assertEqual(postprocess(self.image, raw, Mock())["predictions"], raw)
