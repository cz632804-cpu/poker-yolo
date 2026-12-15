import unittest
from src.poker_rules import evaluate_five


class PokerRulesTests(unittest.TestCase):
    def test_royal_flush(self):
        self.assertEqual(evaluate_five(["AS", "KS", "QS", "JS", "10S"]), "Royal flush")

    def test_wheel_straight(self):
        self.assertEqual(evaluate_five(["AS", "2H", "3D", "4C", "5S"]), "Straight")

    def test_full_house(self):
        self.assertEqual(evaluate_five(["AH", "AD", "AS", "KH", "KC"]), "Full house")

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_five(["AS"] * 5)


if __name__ == "__main__":
    unittest.main()
