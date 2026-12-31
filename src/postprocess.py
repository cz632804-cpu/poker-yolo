"""Pair isolated card corners and check opposite patches on overlapping cards."""
from src.poker_rules import evaluate_five
from src.oriented import associate


def hand_for(boxes):
    if len(boxes) == 5:
        try:
            return evaluate_five([b["card"] for b in boxes])
        except ValueError:
            pass
    return None


def card_regions(image):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 40 or not 0.56 <= w / h <= 0.8:
            continue
        if x == 0 or y == 0 or x+w >= gray.shape[1] or y+h >= gray.shape[0]:
            continue
        if cv2.contourArea(contour) < 0.9 * w * h:
            continue
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            yield x, y, w, h


def corners(boxes, region):
    x, y, w, h = region
    found = {}
    for i, box in enumerate(boxes):
        a, b, c, d = box["bbox_xyxy"]
        u, v = ((a+c)/2-x)/w, ((b+d)/2-y)/h
        if not (0 <= u <= 1 and 0 <= v <= 1):
            continue
        if not (0.06 <= (c-a)/w <= 0.32 and 0.1 <= (d-b)/h <= 0.36):
            return {}
        if u < 0.26 and v < 0.28:
            side = "top"
        elif u > 0.74 and v > 0.72:
            side = "bottom"
        else:
            return {}
        if side in found:
            return {}
        found[side] = i
    return found


def postprocess(image, boxes, predict_crop, *, review_bottom=False):
    kept = dict(enumerate(boxes))
    decisions = []
    for region in sorted(card_regions(image)):
        pair = corners(boxes, region)
        if "bottom" not in pair or not all(i in kept for i in pair.values()):
            continue
        bottom = pair["bottom"]
        top = pair.get("top")
        decision = dict(region_xywh=region, raw_indices=pair, action="keep")
        decisions.append(decision)
        if top is not None and boxes[top]["card"] == boxes[bottom]["card"]:
            del kept[bottom]
            decision.update(action="merge_agree", kept_index=top)
            continue

        # A conflicting pair or a lone inverted index needs two agreeing crop detections.
        x, y, w, h = region
        dx, dy = round(w * 0.15), round(h * 0.15)
        left, upper = max(0, x-dx), max(0, y-dy)
        crop = image[upper:y+h+dy, left:x+w+dx]
        decision["crop_xyxy"] = [left, upper, left + crop.shape[1], upper + crop.shape[0]]
        try:
            review = predict_crop(crop, left, upper)
        except Exception as exc:
            # Preserve the full-image predictions if optional re-inference fails.
            decision["review_error"] = str(exc)
            continue
        decision["crop_predictions"] = review
        match = corners(review, region)
        if len(match) != 2:
            continue
        first, second = review[match["top"]], review[match["bottom"]]
        if first["card"] != second["card"] or min(first["confidence"], second["confidence"]) < 0.6:
            continue
        if top is not None:
            if boxes[top]["card"] != first["card"]:
                # Both crop corners and the original bottom must independently agree.
                if review_bottom and boxes[bottom]["card"] == first["card"]:
                    kept[top] = first
                    del kept[bottom]
                    decision.update(action="confirm_bottom", crop_index=match["top"])
                continue
            del kept[bottom]
            decision.update(action="merge_confirmed", kept_index=top)
        else:
            kept[bottom] = first
            decision.update(action="replace_inverted", crop_index=match["top"])
    protected = {i for decision in decisions for i in decision["raw_indices"].values()}
    if len(kept) > 1:
        associate(image, kept, decisions, predict_crop, protected)
    pair_fan(image, kept, decisions, protected)
    predictions = list(kept.values())
    return dict(predictions=predictions, hand=hand_for(predictions), decisions=decisions)

def pair_fan(image, kept, decisions, protected):
    """Require opposite-looking patches on a connected card surface."""
    import cv2
    from collections import Counter
    from math import hypot

    groups = {}
    for i, box in kept.items():
        if i not in protected:
            groups.setdefault(box["card"], []).append(i)
    if not any(len(ids) > 1 for ids in groups.values()):
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outlines = [c for c in outlines if cv2.contourArea(c) > 1500]
    pairs = []
    for ids in groups.values():
        for i in ids:
            a, b, c, d = map(round, kept[i]["bbox_xyxy"])
            x, y = (a+c)/2, (b+d)/2
            w, h = c-a, d-b
            if min(w, h) < 10:
                continue
            for j in ids:
                e, f, g, k = map(round, kept[j]["bbox_xyxy"])
                u, v = (e+g)/2, (f+k)/2
                if v-y < 2*h or not 2.4 < hypot(u-x, v-y)/hypot(w, h) < 5:
                    continue
                if not (0.75 < (g-e)/w < 1.33 and 0.75 < (k-f)/h < 1.33):
                    continue
                if not any(all(cv2.pointPolygonTest(poly, (x+t*(u-x), y+t*(v-y)), False) >= 0
                               for t in (0, .25, .5, .75, 1)) for poly in outlines):
                    continue
                patch = gray[b:d, a:c]
                margin = round(h * 0.2)
                area = gray[max(0,f-margin):k+margin, max(0,e-margin):g+margin]
                if area.shape[0] < h or area.shape[1] < w or patch.std() < 25:
                    continue
                score = cv2.matchTemplate(area, cv2.flip(patch, -1), cv2.TM_CCOEFF_NORMED).max()
                if score >= 0.8:
                    pairs.append((i, j, float(score)))
    counts = Counter(index for i, j, _ in pairs for index in (i, j))
    for i, j, score in pairs:
        if counts[i] == counts[j] == 1:
            del kept[j]
            decisions.append(dict(action="merge_rotated", raw_indices=dict(top=i, bottom=j),
                                  kept_index=i, correlation=score))
