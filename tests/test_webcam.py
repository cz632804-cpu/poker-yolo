import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.postprocess import postprocess
from src.tracking import Tracker
from src.webcam import run, snapshot


def cards(names="AS KS QS JS 10S", offset=0):
    return [dict(card=name, confidence=.9, bbox_xyxy=[x, 20, x+20, 60])
            for i, name in enumerate(names.split()) for x in [20+i*50+offset]]


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()
        for i in range(3):
            self.state = self.tracker.update(cards(), i*.05)

    def test_motion_and_reordered_boxes(self):
        self.assertEqual(self.state["hand"], "Royal flush")
        moved = self.tracker.update(cards(offset=8)[::-1], .2)
        self.assertEqual([b["track_id"] for b in moved["entities"]], [5,4,3,2,1])
        self.assertEqual(moved["hand"], "Royal flush")
        self.assertIsNone(self.tracker.update(cards(offset=500), .25)["hand"])

    def test_flicker_and_replacement(self):
        changed = cards("2H KS QS JS 10S")
        self.assertIsNone(self.tracker.update(changed, .2)["hand"])
        self.assertEqual(self.tracker.update(cards(), .25)["hand"], "Royal flush")
        self.assertIsNone(self.tracker.update(changed, .3)["hand"])
        self.tracker.update(changed, .35)
        self.assertEqual(self.tracker.update(changed, .4)["hand"], "High card")

    def test_occlusion_and_timeout(self):
        self.assertIsNone(self.tracker.update(cards()[:-1], .2)["hand"])
        self.assertEqual(self.tracker.update(cards(), .25)["hand"], "Royal flush")
        self.assertEqual(self.tracker.update([], .3)["entities"], [])
        self.assertIsNone(self.tracker.update(cards(), 1.1)["hand"])
        for i in range(5):
            self.tracker.update([], 1.2+i*.05)
        self.assertFalse(self.tracker.tracks)

    def test_reset(self):
        self.tracker.reset()
        self.assertIsNone(self.tracker.update(cards(), .2)["hand"])

    def test_ambiguity_and_count(self):
        self.assertIsNone(self.tracker.update(cards(), .2, True)["hand"])
        self.assertIsNone(self.tracker.update(cards("AS KS QS JS 10S 3C"), .25)["hand"])
        weak = cards()
        weak[0]["confidence"] = .2
        self.assertIsNone(self.tracker.update(weak, .3)["hand"])

    def test_competing_labels_at_one_corner(self):
        conflict = cards()
        conflict[1]["bbox_xyxy"] = conflict[0]["bbox_xyxy"]
        for i in range(5):
            result = self.tracker.update(conflict, .2+i*.05)
        self.assertTrue(result["uncertain"])
        self.assertIsNone(result["hand"])

    def test_duplicate_entities(self):
        for i in range(6):
            state = self.tracker.update(cards("AS KS QS JS AS"), .15+i*.05)
        self.assertEqual(len(state["entities"]), 5)
        self.assertIsNone(state["hand"])


    def test_loss_expires_and_cannot_show_current_hand(self):
        lost = self.tracker.update(cards()[:-1], .2)
        self.assertEqual(lost["state"], "TEMPORARILY LOST")
        self.assertIsNone(lost["hand"])
        self.assertEqual(lost["history"]["hand"], "Royal flush")
        expired = self.tracker.update([], .5)
        self.assertEqual(expired["state"], "UNCERTAIN")
        self.assertIsNone(expired["history"])

    def test_conflicting_corner_cannot_vote(self):
        same = cards("AC KC")
        same[1]["bbox_xyxy"] = same[0]["bbox_xyxy"]
        for n in range(6):
            state = self.tracker.update(same, .2+n*.05)
        self.assertTrue(all(b["conflict"] and not b["stable"] for b in state["entities"]))

    def test_config_and_hysteresis(self):
        with self.assertRaises(ValueError):
            Tracker(window=6, quorum=3)
        tracker = Tracker(window=7, quorum=4)
        for n in range(4):
            state = tracker.update(cards(), n*.05)
            self.assertEqual(state["state"], "LIVE" if n == 3 else "UNCERTAIN")
        for n in range(3):
            state = tracker.update(cards("2H KS QS JS 10S"), .2+n*.05)
            self.assertIsNone(state["hand"])
            self.assertIsNone(state["history"])
        self.assertEqual(tracker.update(cards(), .4)["state"], "LIVE")

    def test_misses_expire_even_at_high_fps(self):
        for i in range(4):
            state = self.tracker.update([], .11+i*.01)
        self.assertIsNone(state["history"])
        self.assertIsNone(self.tracker.update(cards(), .16)["hand"])

    def test_jitter_retains_id(self):
        result = self.tracker.update(cards("AS", offset=-31), .2)
        self.assertTrue(result["entities"][0]["stable"])
        self.assertGreater(result["entities"][0]["display_bbox"][0], -11)


class FanTests(unittest.TestCase):
    def test_opposite_patches_require_connected_surface(self):
        frame = np.full((220, 320, 3), 255, np.uint8)
        patch = frame[20:60, 30:50]
        patch[5:15, 2:10] = 0
        patch[23:35, 7:16] = 0
        frame[150:190, 130:150] = cv2.flip(patch, -1)
        boxes = cards("AS AS")
        boxes[0]["bbox_xyxy"] = [30,20,50,60]
        boxes[1]["bbox_xyxy"] = [130,150,150,190]
        self.assertEqual(len(postprocess(frame, boxes, Mock())["predictions"]), 1)
        frame[:, 80:100] = 0
        self.assertEqual(len(postprocess(frame, boxes, Mock())["predictions"]), 2)


class WebcamTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model=Path("test.pt"), video=None, camera=0, headless=True,
                                    max_frames=3, conf=.4, imgsz=640, device="cpu", save_every=0)
        self.frame = np.zeros((200, 320, 3), np.uint8)
        self.cap = Mock()
        self.cap.read.return_value = (True, self.frame)
        self.load = self.enterContext(patch("src.webcam.load_model"))
        self.enterContext(patch("src.webcam.cv2.VideoCapture", return_value=self.cap))
        self.predict = self.enterContext(patch("src.webcam.predict_frame"))
        self.predict.return_value = (dict(postprocessed=dict(predictions=cards(), decisions=[])), None)

    def test_loop(self):
        stats = run(self.args)
        self.assertEqual(stats["frames_with_hand"], 1)
        self.load.assert_called_once()
        self.cap.release.assert_called_once()

    def test_open_failure(self):
        self.cap.isOpened.return_value = False
        with self.assertRaises(OSError):
            run(self.args)
        self.cap.release.assert_called_once()

    def test_read_failure(self):
        self.cap.read.return_value = False, None
        with self.assertRaises(OSError):
            run(self.args)
        self.cap.release.assert_called_once()

    def test_inference_failure(self):
        self.predict.side_effect = RuntimeError("error")
        with self.assertRaises(RuntimeError):
            run(self.args)
        self.cap.release.assert_called_once()

    def test_keys(self):
        self.args.headless = False
        with patch("src.webcam.cv2.namedWindow"), patch("src.webcam.cv2.imshow"), \
             patch("src.webcam.cv2.getWindowProperty", return_value=1), \
             patch("src.webcam.cv2.waitKey", side_effect=map(ord,"rsq")), \
             patch("src.webcam.snapshot") as save, patch("src.webcam.cv2.destroyAllWindows") as close:
            self.assertEqual(run(self.args)["frames_with_hand"], 0)
            save.assert_called_once()
            close.assert_called_once()
            self.cap.release.assert_called_once()

    def simulate(self, keys):
        self.args.headless = False
        self.args.max_frames = 20
        self.predict.side_effect = lambda *a, **k: (dict(postprocessed=dict(predictions=cards(), decisions=[])), None)
        with patch("src.webcam.cv2.namedWindow"), patch("src.webcam.cv2.imshow"), \
             patch("src.webcam.cv2.getWindowProperty", return_value=1), \
             patch("src.webcam.cv2.waitKey", side_effect=map(ord, keys)), \
             patch("src.webcam.snapshot") as save, patch("src.webcam.cv2.destroyAllWindows"):
            run(self.args)
            return [call.args[2] for call in save.call_args_list]

    def test_pause_resume_and_reset(self):
        first, frozen, cleared, resumed = self.simulate(".. SSSRS SQ")[1:]
        self.assertEqual(first["display_mode"], "PAUSED")
        self.assertEqual(first["frame_number"], frozen["frame_number"])
        self.assertEqual(frozen["stable"]["hand"], "Royal flush")
        self.assertIsNone(cleared["stable"]["hand"])
        self.assertEqual(resumed["display_mode"], "UNCERTAIN")
        self.assertEqual(self.cap.read.call_count, 5)

    def test_lock_unlock_and_save(self):
        locked, unlocked = self.simulate("..LSLSQ")
        self.assertEqual(locked["display_mode"], "LOCKED")
        self.assertEqual(locked["locked_snapshot"]["frame_number"], 3)
        self.assertEqual(locked["frame_number"], 4)
        self.assertIsNone(unlocked["locked_snapshot"])
        self.assertEqual(unlocked["display_mode"], "LIVE")

    def test_quit_while_paused_and_locked(self):
        view, = self.simulate(" LSQ")
        self.assertTrue(view["paused"])
        self.assertIsNotNone(view["locked_snapshot"])
        self.cap.release.assert_called_once()
        self.assertEqual(self.predict.call_count, 1)

    def test_snapshots(self):
        with TemporaryDirectory() as root:
            a, b = [snapshot(self.frame, self.frame, {"status":"unverified"}, Path(root)) for _ in range(2)]
            self.assertNotEqual(a,b)
            self.assertEqual(json.loads((a/"predictions.json").read_bytes())["status"],"unverified")
            self.assertTrue((a/"frame.png").is_file() and (a/"annotated.png").is_file())
