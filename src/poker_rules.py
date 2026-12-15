"""Pure-Python five-card poker hand evaluator (no wildcards or jokers)."""
from collections import Counter

RANKS = {str(n): n for n in range(2, 11)} | {"J": 11, "Q": 12, "K": 13, "A": 14}
SUITS = {"S", "H", "D", "C"}


def normalize_card(label: str) -> str:
    """Normalize common YOLO card labels such as '10S', 'AS', '2H'."""
    card = label.strip().upper().replace("_", "").replace("-", "")
    if len(card) < 2 or card[-1] not in SUITS or card[:-1] not in RANKS:
        raise ValueError(f"Unknown card class: {label!r}; expected 2S...AS, 2H...AH, etc.")
    return card


def evaluate_five(cards: list[str]) -> str:
    """Return the standard five-card hand name; this is not a score comparator."""
    normalized = [normalize_card(c) for c in cards]
    if len(normalized) != 5 or len(set(normalized)) != 5:
        raise ValueError("Exactly five distinct cards are required")
    ranks = [RANKS[c[:-1]] for c in normalized]
    suits = [c[-1] for c in normalized]
    counts = sorted(Counter(ranks).values(), reverse=True)
    distinct = sorted(set(ranks))
    straight = len(distinct) == 5 and (distinct[-1] - distinct[0] == 4 or distinct == [2, 3, 4, 5, 14])
    flush = len(set(suits)) == 1
    if straight and flush:
        return "Royal flush" if distinct == [10, 11, 12, 13, 14] else "Straight flush"
    if counts == [4, 1]:
        return "Four of a kind"
    if counts == [3, 2]:
        return "Full house"
    if flush:
        return "Flush"
    if straight:
        return "Straight"
    if counts == [3, 1, 1]:
        return "Three of a kind"
    if counts == [2, 2, 1]:
        return "Two pair"
    if counts == [2, 1, 1, 1]:
        return "One pair"
    return "High card"
