import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.evaluate import compare, metrics, read_labels, run
from src.poker_rules import evaluate_five


def report(cards, name="a.jpg"):
    cards = cards.split()
    hand = evaluate_five(cards) if len(cards) == len(set(cards)) == 5 else None
    return dict(image=name, predictions=[dict(card=c) for c in cards], hand=hand)


class EvaluationTests(unittest.TestCase):
    def check_cards(self, cards, truth="AS KS QS JS 10S"):
        return compare(report(cards), (truth.split(), truth, ""))

    def test_correct(self):
        row = self.check_cards("KS AS QS JS 10S")
        self.assertEqual((row["status"], row["hand_correct"], row["flags"]), ("correct", 1, ""))

    def test_missing(self):
        row = self.check_cards("AS KS QS JS")
        self.assertEqual(row["missing"], "10S")
        self.assertIn("count_mismatch", row["flags"])
        self.assertEqual(row["hand_correct"], 0)

    def test_extra(self):
        row = self.check_cards("AS KS QS JS 10S 3C")
        self.assertEqual(row["extra"], "3C")
        self.assertIn("class_set_mismatch", row["flags"])

    def test_wrong_hand(self):
        row = self.check_cards("AS KS QS JS 3C")
        self.assertIn("hand_mismatch", row["flags"])
        self.assertNotIn("count_mismatch", row["flags"])

    def test_duplicate(self):
        row = self.check_cards("AS AS", "AS")
        self.assertIn("suspected_duplicate", row["flags"])
        self.assertEqual((row["extra"], row["exact_card_set"]), ("AS", 0))

    def test_empty_and_unverified(self):
        unknown = compare(report(""))
        self.assertEqual(unknown["status"], "unverified")
        self.assertIsNone(metrics([unknown])["exact_card_set"]["accuracy"])
        stats = metrics([unknown, self.check_cards("")])
        self.assertEqual(stats["missing_card_labels"], 5)
        self.assertEqual(stats["exact_card_set"]["total"], 1)

    def test_bad_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text("filename,cards,complete\na.jpg,AS as,true\nb.jpg,X,true\nc.jpg,,true\n"
                            "d.jpg,AS,false\ne.jpg,AS,true\ne.jpg,KH,true\n", encoding="utf-8-sig")
            rows = [compare(report("AS", k), v) for k, v in read_labels(path).items()]
            self.assertEqual(metrics(rows)["statuses"], {"invalid_annotation": 4, "unverified": 1})
            self.assertIsNone(metrics(rows)["extra_card_labels"])

    @patch("src.evaluate.save_image", side_effect=lambda path, *_: path.write_bytes(b"img"))
    @patch("src.evaluate.infer")
    @patch("src.evaluate.load_model")
    def test_batch(self, load, infer, save):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.jpg", "a.png"):
                (root / name).touch()
            csv = root / "ground_truth.csv"
            csv.write_text("filename,cards\na.jpg,AS\na.png,KH\n", encoding="utf-8")
            def predict(m, p, c, model):
                raw = report("AS AS", p.name)
                raw["postprocessed"] = dict(predictions=[dict(card="AS")], hand=None)
                return raw, None

            infer.side_effect = predict
            first, second = [run(root / "model.pt", root, csv, 0.4, root / "out") for _ in range(2)]
            self.assertNotEqual(first, second)
            self.assertEqual((load.call_count, infer.call_count), (2, 4))
            self.assertEqual(len(list((first / "predictions").glob("*.json"))), 2)
            self.assertTrue((first / "errors/a.png.jpg").is_file())
            stats = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["raw"]["exact_card_set"]["accuracy"], 0)
            self.assertEqual(stats["exact_card_set"]["accuracy"], 0.5)
            self.assertIsNone(stats["five_card_hand"]["accuracy"])
