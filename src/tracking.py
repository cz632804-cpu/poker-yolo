"""Spatial tracking of corner representatives, independent of predicted class."""
from collections import Counter, deque
from dataclasses import dataclass
from math import hypot
from statistics import median

from src.postprocess import hand_for


@dataclass
class Track:
    uid: int
    center: tuple
    scale: float
    seen: float
    votes: deque
    rect: list
    weights: deque
    evidence: float
    label: str | None = None
    misses: int = 0


def geometry(box):
    a, b, c, d = box["bbox_xyxy"]
    return ((a+c)/2, (b+d)/2), max(1, hypot(c-a, d-b))


class Tracker:
    def __init__(self, window=5, quorum=3, timeout=.6, max_misses=4, gate=.9, hold=.35, switch_margin=.15):
        if not (window >= quorum > window/2 and quorum >= 2 and 0 < timeout <= 10
                and 0 <= hold <= 10 and max_misses >= 1 and 0 < gate <= 3 and 0 <= switch_margin <= 1):
            raise ValueError("Require a strict majority of at least two votes, positive timeout, misses and gate")
        self.switch_margin = switch_margin
        self.window, self.quorum = window, quorum
        self.timeout, self.max_misses, self.gate, self.hold = timeout, max_misses, gate, hold
        self.last = None
        self.tracks = {}
        self.next_id = 1

    def reset(self):
        self.tracks.clear()
        self.last = None

    def update(self, boxes, now, uncertain=False, blurred=False):
        for uid, t in list(self.tracks.items()):
            if now - t.seen > self.timeout or now < t.seen or t.misses >= self.max_misses:
                del self.tracks[uid]

        positions = [geometry(b) for b in boxes]
        # Competing labels at one corner cannot establish two physical cards.
        conflicts = set()
        for i, ((x, y), scale) in enumerate(positions):
            for j, ((u, v), other) in enumerate(positions[:i]):
                if hypot(x-u, y-v) < .35 * min(scale, other):
                    uncertain = True
                    conflicts.update((i, j))
        # Estimate common camera motion only from unique, confirmed anchors.
        shifts = []
        frequencies = Counter(b["card"] for b in boxes)
        anchors = Counter(t.label for t in self.tracks.values())
        if not blurred:
            for i, ((x, y), scale) in enumerate(positions):
                card = boxes[i]["card"]
                if i in conflicts or frequencies[card] != 1 or anchors[card] != 1:
                    continue
                t = next(t for t in self.tracks.values() if t.label == card)
                dx, dy = x-t.center[0], y-t.center[1]
                if not t.misses and hypot(dx, dy) < 1.5*min(scale, t.scale):
                    shifts.append((dx, dy))
        dx, dy = map(median, zip(*shifts)) if len(shifts) >= 3 else (0, 0)
        candidates = []
        for i, ((x, y), scale) in enumerate(positions):
            for uid, t in self.tracks.items():
                distance = hypot(x-t.center[0]-dx, y-t.center[1]-dy) / min(scale, t.scale)
                if distance <= self.gate and 0.55 < scale/t.scale < 1.8:
                    # Small tie-breakers for nearby competitors, never a class-only match.
                    penalty = .12 * (t.label is not None and t.label != boxes[i]["card"])
                    candidates.append((distance + penalty + .04*t.misses, uid, i))

        # One-to-one assignment. A class change must compete at the same location.
        used, matches = set(), {}
        for _, uid, i in sorted(candidates):
            if uid not in used and i not in matches:
                matches[i] = uid
                used.add(uid)
        for uid, t in self.tracks.items():
            if uid not in used:
                t.misses += 1
                # A missing frame is no class evidence. Expiration bounds the memory.

        visible = []
        for i, box in enumerate(boxes):
            center, scale = positions[i]
            if i not in matches:
                t = Track(self.next_id, center, scale, now, deque(maxlen=self.window), box['bbox_xyxy'],
                          deque(maxlen=self.window), now)
                self.tracks[t.uid] = t
                self.next_id += 1
            else:
                t = self.tracks[matches[i]]
            t.center, t.scale, t.seen, t.misses = center, scale, now, 0
            if now - t.evidence > self.timeout:
                t.votes.clear()
                t.weights.clear()
                t.label = None
            valid_vote = not blurred and i not in conflicts and box["confidence"] >= .4
            if valid_vote:
                t.evidence = now
                t.votes.append(box["card"])
                t.weights.append(box["confidence"])
            scores = Counter()
            for card, weight in zip(t.votes, t.weights):
                scores[card] += weight
            if scores:
                label, score = scores.most_common(1)[0]
                margin = self.switch_margin if t.label and label != t.label else 0
                rival = max((v for k, v in scores.items() if k != label), default=0)
                if t.votes.count(label) >= self.quorum and score > rival * (1 + margin):
                    t.label = label
                elif t.label and t.votes.count(t.label) < max(2, self.quorum-1):
                    t.label = None
            stable = valid_vote and t.label == box["card"]
            t.rect = [.45*old + .55*new for old, new in zip(t.rect, box["bbox_xyxy"])]
            visible.append(dict(**box, track_id=t.uid, stable=stable, votes=list(t.votes),
                                vote_scores=dict(scores), voted_card=t.label, display_bbox=t.rect, conflict=i in conflicts))
        ready = not uncertain and len(visible) == 5 and all(b["stable"] for b in visible)
        hand = hand_for(visible) if ready else None
        current = {b["track_id"]: b["card"] for b in visible}
        status, history = "UNCERTAIN", None
        if hand:
            status = "LIVE"
            self.last = (now, current, hand)
        elif self.last:
            when, previous, old_hand = self.last
            valid = (0 <= now-when <= self.hold and all(
                uid in self.tracks and self.tracks[uid].misses < self.max_misses
                for uid in previous))
            if not valid or (not blurred and (not current.items() <= previous.items() or uncertain)):
                self.last = None
            elif blurred or (len(current) < 5 and all(b["stable"] for b in visible)):
                status = "TEMPORARILY LOST"
                history = dict(hand=old_hand, cards=list(previous.values()), age_ms=round((now-when)*1000))
        return dict(entities=visible, hand=hand, state=status, history=history,
                    uncertain=status != "LIVE", blurred=blurred, motion_xy=[dx, dy])
