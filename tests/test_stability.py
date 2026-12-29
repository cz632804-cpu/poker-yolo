import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.diagnostics import Trace, events_between, quality
from src.tracking import Tracker


def detections(names, dx=0, confidence=.9):
    return [dict(card=name, confidence=confidence, bbox_xyxy=[x,10,x+20,50])
            for i,name in enumerate(names) for x in [20+i*55+dx]]


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()
        self.cards = "2S 3S 4S 5S 6S".split()
        for i in range(5):
            self.live = self.tracker.update(detections(self.cards), i/30)

    def test_all_classes(self):
        for rank in [str(n) for n in range(2,11)] + list("JQKA"):
            for suit in "SHDC":
                name = rank + suit
                tracker = Tracker()
                for i in range(3):
                    result = tracker.update(detections([name]), i/30)
                self.assertEqual(result["entities"][0]["voted_card"], name)

    def test_global_shift(self):
        result = self.tracker.update(detections(self.cards, dx=46), .2)
        self.assertEqual([b["track_id"] for b in result["entities"]], [1,2,3,4,5])
        self.assertEqual(result["state"], "LIVE")

    def test_weighted_switch(self):
        other = detections(["AH"]+self.cards[1:], confidence=.42)
        for i in range(3):
            state = self.tracker.update(other, .2+i*.05)
            self.assertIsNone(state["hand"])
        self.assertEqual(state["entities"][0]["voted_card"], "2S")
        self.assertEqual(self.tracker.update(other, .4)["hand"], "High card")

    def test_blur_and_expiry(self):
        motion = detections(["AD"]+self.cards[1:])
        for i in range(3):
            lost = self.tracker.update(motion, .2+i*.05, blurred=True)
            self.assertEqual(lost["state"], "TEMPORARILY LOST")
            self.assertEqual(lost["entities"][0]["votes"], ["2S"]*5)
            self.assertIsNone(lost["hand"])
        self.assertEqual(self.tracker.update(detections(self.cards), .35)["state"], "LIVE")
        for i in range(9):
            expired = self.tracker.update(motion, .4+i*.1, blurred=True)
        self.assertIsNone(expired["history"])
        self.assertFalse(expired["entities"][0]["votes"])
        self.assertIsNone(self.tracker.update(motion, 1.3)["hand"])

    def test_quality_direction_and_disable(self):
        sharp = np.random.default_rng(42).integers(0,256,(160,180,3),dtype=np.uint8)
        blurred = cv2.filter2D(sharp,-1,np.ones((1,41),np.float32)/41)
        self.assertFalse(quality(sharp, [], 25)["blurred"])
        self.assertTrue(quality(blurred, [], 25)["blurred"])
        self.assertFalse(quality(blurred, [], 0)["blurred"])

    def test_event_classification(self):
        changed = self.tracker.update(detections(["7D","7D"]), .2)
        events = events_between(self.live, changed)
        for event in ("missing_track","class_change","suspected_duplicate"):
            self.assertIn(event,events)
        self.tracker.reset()
        new = self.tracker.update(detections(self.cards), .3)
        self.assertIn("possible_id_change", events_between(self.live,new))

    def test_event_clips_and_limits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = Trace(root, radius=2, cooldown=0, limit=1, mb=1)
            for i in range(10):
                state = self.live if i%4 != 2 else self.tracker.update([], .2)
                trace.add(np.zeros((40,60,3),np.uint8), dict(frame_number=i+1,
                          stable=state,timestamp=str(i),status="unverified"), i)
            self.assertLessEqual(len(trace.buffer),5)
            trace.close()
            files = list(root.glob("events/*/event.json"))
            self.assertEqual(len(files),1)
            meta = json.loads(files[0].read_bytes())
            self.assertEqual(meta["frames"],[1,2,3,4,5])
            self.assertEqual(meta["status"],"unverified")
            self.assertEqual(len(list(files[0].parent.glob("*.jpg"))),5)
            self.assertLess(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),1024**2)

    def test_trace_budget(self):
        with TemporaryDirectory() as tmp:
            trace = Trace(Path(tmp), mb=1)
            trace.add(None, dict(stable=self.live,frame_number=1,payload="x"*(1024**2)),0)
            trace.close()
            self.assertTrue(trace.full)
            self.assertEqual((Path(tmp)/"frames.jsonl").stat().st_size,0)
