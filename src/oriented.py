"""Associate printed indices in a card-aligned coordinate system."""
from math import hypot

import cv2
import numpy as np


def surfaces(image):
    # Neutral card stock separates from a bright wooden table better than intensity alone.
    scale = min(1., 720 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (0, 0, 145), (180, 40, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for outline in contours:
        rect = cv2.minAreaRect(outline)
        a, b = sorted(rect[1])
        if a < 32 or cv2.contourArea(outline) < .88*a*b or a*b > .93*mask.size:
            continue
        points = cv2.boxPoints(rect) / scale
        sides = np.roll(points, -1, axis=0) - points
        long_axis = max(sides, key=np.linalg.norm) / (b/scale)
        # One isolated card or a straight row joined along the long edges.
        # The number of cells follows the physical aspect ratio, never a hand size.
        for n in sorted({1, round(b/(a*.67))}, reverse=True):
            width, height = (a,b) if n == 1 else (b/n,a)
            if not .56 <= width/height <= .79:
                continue
            right = np.array([long_axis[1], -long_axis[0]]) if n == 1 else long_axis
            down = np.array([-right[1], right[0]])
            if (down[1] if abs(down[1]) >= abs(down[0]) else -down[0]) < 0:
                right, down = -right, -down
            u, v = right*(width/scale), down*(height/scale)
            center = points.mean(axis=0)
            for k in range(n):
                origin = center + (k-n/2)*u - v/2
                yield np.array([origin, origin+u, origin+u+v, origin+v], np.float32), n


def indices(boxes, quad, require_pair=True):
    u, v = quad[1]-quad[0], quad[3]-quad[0]
    width, height = np.linalg.norm(u), np.linalg.norm(v)
    sides = {"top": [], "bottom": []}
    for i, box in boxes.items():
        a,b,c,d = box["bbox_xyxy"]
        delta = np.array([(a+c)/2, (b+d)/2]) - quad[0]
        x, y = delta.dot(u)/width**2, delta.dot(v)/height**2
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        # On nearly axis-aligned cards the long direction of the index
        # distinguishes a single landscape card from two touching portraits.
        alignment = abs(v[1])/height
        if (alignment > .96 and c-a > 1.4*(d-b)) or (alignment < .28 and d-b > 1.4*(c-a)):
            return None
        if not .09 < hypot(c-a,d-b)/height < .49:
            return None
        if x < .29 and y < .30:
            side = "top"
        elif x > .71 and y > .70:
            side = "bottom"
        else:
            return None
        # Multiple labels at one printed corner must physically overlap.
        for j in sides[side]:
            e,f,g,h = boxes[j]["bbox_xyxy"]
            if hypot(a+c-e-g,b+d-f-h) > .55*min(hypot(c-a,d-b),hypot(g-e,h-f)):
                return None
        sides[side].append(i)
    return sides if not require_pair or all(sides.values()) else None


def rectify(image, quad):
    width, height = 240, 360
    dest = np.float32([[36,54],[276,54],[276,414],[36,414]])
    transform = cv2.getPerspectiveTransform(quad, dest)
    return cv2.warpPerspective(image, transform, (width+72,height+108)), dest


def associate(image, kept, decisions, predict_crop, protected):
    for quad, cells in surfaces(image):
        sides = indices(kept, quad)
        if not sides:
            continue
        ids = sides["top"] + sides["bottom"]
        if protected.intersection(ids):
            continue
        protected.update(ids)
        evidence = []
        for group in sides.values():
            evidence.append({kept[i]["card"]: max(kept[j]["confidence"] for j in group
                              if kept[j]["card"] == kept[i]["card"]) for i in group})
        top, bottom = evidence
        common = top.keys() & bottom.keys()
        scores = {card: top[card]+bottom[card] for card in common}
        ranked = sorted(scores, key=scores.get, reverse=True)
        decision = dict(action="keep", cells=cells, polygon=quad.tolist(), corner_candidates=sides,
                        raw_indices={key: group[0] for key,group in sides.items()}, scores=scores)
        decisions.append(decision)
        winner = None
        if ranked and (len(ranked) == 1 or scores[ranked[0]]-scores[ranked[1]] >= .2):
            winner = ranked[0]
            if any(max(side.values())-side[winner] > .2 for side in evidence):
                winner = None
        if winner is None:
            # Recheck both corners upright. Refuse an unsupported or ambiguous correction.
            crop, dest = rectify(image, quad)
            try:
                review = predict_crop(crop, 0, 0)
            except Exception as exc:
                decision["review_error"] = str(exc)
                continue
            decision["rectified_predictions"] = review
            decision["rectified_polygon"] = dest.tolist()
            pair = indices(dict(enumerate(review)), dest, require_pair=False)
            # A single rectified reading can resolve a weak conflicting corner only
            # when it corrects that exact location and agrees with the stronger opposite end.
            if pair and len(review) == 1 and len(ids) == 2:
                side = next((name for name, group in pair.items() if group), None)
                if side:
                    other = "bottom" if side == "top" else "top"
                    weak, strong = (kept[sides[name][0]] for name in (side, other))
                    check = review[0]
                    if (check["card"] == strong["card"] != weak["card"]
                            and strong["confidence"] - weak["confidence"] >= .2
                            and check["confidence"] >= max(.5, weak["confidence"] + .08)):
                        keep = sides[other][0]
                        decision.update(action="cross_confirmed", kept_index=keep, card=strong["card"])
                        del kept[sides[side][0]]
                continue
            if not pair or any(len(group) != 1 for group in pair.values()):
                continue
            first, second = [review[group[0]] for group in pair.values()]
            if (first["card"] != second["card"] or min(first["confidence"],second["confidence"]) < .6
                    or first["card"] not in top.keys() | bottom.keys()):
                continue
            winner = first["card"]
        best = max((i for i in ids if kept[i]["card"] == winner), key=lambda i: kept[i]["confidence"])
        decision.update(action="merge_oriented", kept_index=best, card=winner)
        for i in ids:
            if i != best:
                del kept[i]
