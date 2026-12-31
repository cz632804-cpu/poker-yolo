import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from src.postprocess import postprocess


def scene(angle, count=1):
    image = np.zeros((600, 800, 3), np.uint8)
    x = 400-50*count
    cv2.rectangle(image, (x,225), (x+100*count,375), (255,255,255), -1)
    matrix = cv2.getRotationMatrix2D((400,300), angle, 1)
    boxes = []
    for i in range(count):
        for cx, cy in [(x+14,248), (x+86,352)]:
            center = matrix @ [cx+100*i, cy, 1]
            extent = np.abs(matrix[:,:2]) @ [9,16]
            boxes.append(dict(card="4H", confidence=.85,
                              bbox_xyxy=np.r_[center-extent, center+extent].tolist()))
    return cv2.warpAffine(image,matrix,(800,600)), boxes


class OrientedTests(unittest.TestCase):
    def test_rotation_and_touching(self):
        for angle in (0, 17, -33, 45, 70, 90, 133, 180):
            for count in (1, 2, 3, 6):
                with self.subTest(angle=angle, count=count):
                    image, boxes = scene(angle,count)
                    result = postprocess(image, boxes, Mock(return_value=[]))
                    self.assertEqual(len(result["predictions"]),count)
                    self.assertEqual(len(boxes),2*count)

    def test_unrelated_single_corners(self):
        for angle in (0, 23, 90):
            image, boxes = scene(angle,2)
            unrelated = [boxes[0],boxes[3]]
            self.assertEqual(postprocess(image,unrelated,Mock(return_value=[]))["predictions"],unrelated)

    def test_close_competitors_unchanged(self):
        image, boxes = scene(90)
        boxes.extend([dict(b,card="5H",confidence=.84) for b in boxes])
        result = postprocess(image, boxes, Mock(return_value=[]))
        self.assertEqual(result["predictions"],boxes)

    def test_opposite_corners_resolve_competition(self):
        image, boxes = scene(90)
        boxes.append(dict(boxes[0],card="5H",confidence=.88))
        result = postprocess(image, boxes, Mock(return_value=[]))
        self.assertEqual([b["card"] for b in result["predictions"]],["4H"])

    def test_conflict_requires_evidence_at_weaker_end(self):
        image, boxes = scene(-90)
        boxes[0].update(card="8H",confidence=.41)
        for rect,expected in [([228,320,260,397],2),([55,66,85,140],1)]:
            review = [dict(card="4H",confidence=.71,bbox_xyxy=rect)]
            result = postprocess(image,boxes,Mock(return_value=review))
            self.assertEqual(len(result["predictions"]),expected)
