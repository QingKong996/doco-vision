from pathlib import Path
import tempfile
import unittest

from voc import development_sets


class DevelopmentSplitTests(unittest.TestCase):
    def test_only_training_sets_feed_the_fit(self):
        with tempfile.TemporaryDirectory() as root:
            for year, split, names in [(2007, "train", "000001\n000002\n"),
                                       (2012, "trainval", "2008_000001\n"),
                                       (2007, "val", "000003\n000004\n")]:
                base = Path(root) / f"VOC{year}/ImageSets/Main"
                base.mkdir(parents=True, exist_ok=True)
                (base / f"{split}.txt").write_text(names)
            a, b, val = development_sets(root, None, None)
            self.assertEqual({p.stem for p in a}, {"000001", "000002"})
            self.assertEqual([p.stem for p in b], ["2008_000001"])
            self.assertEqual({p.stem for p in val}, {"000003", "000004"})
            self.assertEqual(development_sets(root, 1, 1), (a[:1], b[:1], val[:1]))
            (base / "val.txt").write_text("000002\n")
            with self.assertRaisesRegex(ValueError, "Duplicate image IDs"):
                development_sets(root, None, None)
