"""Conservative pairing for isolated, upright, light cards on darker backgrounds."""
from src.poker_rules import evaluate_five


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


def postprocess(image, boxes, predict_crop):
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
                continue
            del kept[bottom]
            decision.update(action="merge_confirmed", kept_index=top)
        else:
            kept[bottom] = first
            decision.update(action="replace_inverted", crop_index=match["top"])
    predictions = list(kept.values())
    return dict(predictions=predictions, hand=hand_for(predictions), decisions=decisions)
