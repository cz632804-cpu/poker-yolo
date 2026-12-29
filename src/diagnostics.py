"""Frame quality and bounded, opt-in diagnostic clips."""
import json
from collections import deque
from statistics import median

import cv2

from src.detect import new_run


def quality(frame, boxes, threshold):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # A horizontal smear can preserve strong vertical derivatives (and vice versa).
    xx = cv2.Sobel(gray, cv2.CV_32F, 2, 0, ksize=1)
    yy = cv2.Sobel(gray, cv2.CV_32F, 0, 2, ksize=1)
    def sharpness(x, y):
        return min(cv2.meanStdDev(x)[1].item(), cv2.meanStdDev(y)[1].item()) ** 2

    whole = sharpness(xx, yy)
    samples = []
    for box in boxes:
        x, y, u, v = [max(0, round(z)) for z in box["bbox_xyxy"]]
        patch = xx[y:v, x:u]
        if patch.size:
            samples.append(dict(width=patch.shape[1], height=patch.shape[0],
                                sharpness=round(sharpness(patch, yy[y:v, x:u]), 2)))
    score = median(s["sharpness"] for s in samples) if samples else whole
    return dict(global_variance=round(whole, 2), score=round(score, 2), corners=samples,
                threshold=threshold, blurred=score < threshold)


def events_between(previous, state):
    old = {b["track_id"]: b["card"] for b in previous.get("entities", [])}
    new = {b["track_id"]: b["card"] for b in state["entities"]}
    events = []
    if state["blurred"] and not previous.get("blurred"):
        events.append("blur")
    if any(old[i] != new[i] for i in old.keys() & new.keys()):
        events.append("class_change")
    if old.keys() - new.keys():
        events.append("missing_track")
    if any(b["conflict"] for b in state["entities"]) or len(set(new.values())) < len(new):
        events.append("suspected_duplicate")
    if any(old[i] in new.values() for i in old.keys() - new.keys()):
        events.append("possible_id_change")
    if previous.get("state") == "TEMPORARILY LOST" and state["state"] == "LIVE":
        events.append("recovered")
    return events


class Trace:
    """One budget for JSONL and automatic clips. Never remove earlier captures."""
    def __init__(self, folder, radius=0, cooldown=2., limit=12, mb=64):
        if not 0 <= radius <= 12 or not 0 <= cooldown <= 3600 or not 0 <= limit <= 100 or not 1 <= mb <= 1024:
            raise ValueError("Invalid trace limits")
        self.folder = folder
        self.file = (folder / "frames.jsonl").open("xb")
        self.left = mb * 1024**2
        self.radius, self.cooldown, self.limit = radius, cooldown, limit
        self.buffer = deque(maxlen=2*radius+1)
        self.pending = None
        self.next_time = 0
        self.previous = {}
        self.recent = {}
        self.full = False

    def add(self, frame, report, now):
        if self.full:
            return
        state = report["stable"]
        kinds = events_between(self.previous, state)
        n = report["frame_number"]
        for box in state["entities"]:
            card, uid = box["card"], box["track_id"]
            if card in self.recent:
                last, previous_id = self.recent[card]
                if previous_id != uid and 1 < n-last <= 12 and "possible_id_change" not in kinds:
                    kinds.append("possible_id_change")
            self.recent[card] = (n, uid)
        self.previous = state
        report["events"] = kinds
        line = json.dumps(report, ensure_ascii=False).encode() + b"\n"
        if len(line) > self.left:
            self.full = True
            print("Trace budget reached. Automatic recording stopped.")
            return
        self.file.write(line)
        self.left -= len(line)
        if not self.radius or not self.limit:
            return
        scale = min(1., 960/max(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok and data.nbytes + len(line) <= 1024**2:
            self.buffer.append((n, data, line, frame.shape[:2]))
        if kinds and self.pending is None and now >= self.next_time:
            self.pending = (n, kinds, report["timestamp"])
            self.next_time = now + self.cooldown
        if self.pending and n >= self.pending[0] + self.radius:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        n, kinds, timestamp = self.pending
        self.pending = None
        items = [item for item in self.buffer if abs(item[0]-n) <= self.radius]
        if not any(item[0] == n for item in items):
            return
        meta = dict(status="unverified", trigger=n, events=kinds, timestamp=timestamp,
                    frames=[i for i, *_ in items], original_hw=items[0][3])
        payload = json.dumps(meta, indent=2).encode()
        size = len(payload) + sum(data.nbytes + len(line) for _, data, line, _ in items)
        if size > self.left:
            self.limit = 0
            return
        folder = new_run(self.folder / "events")
        (folder / "event.json").write_bytes(payload)
        with (folder / "frames.jsonl").open("xb") as file:
            for i, data, line, _ in items:
                (folder / f"{i:06}.jpg").write_bytes(data.tobytes())
                file.write(line)
        self.left -= size
        self.limit -= 1

    def reset(self):
        self.flush()
        self.buffer.clear()
        self.recent.clear()
        self.previous = {}

    def close(self):
        self.file.close()
        self.flush()
