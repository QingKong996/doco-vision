from pathlib import Path
import tempfile
import unittest

from voc import development_sets, image_digest, validation_set


class DevelopmentSplitTests(unittest.TestCase):
    def test_replay_rejects_changed_validation_ids_and_incompatible_runs(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "VOC2007/ImageSets/Main"
            folder.mkdir(parents=True)
            file = folder / "val.txt"
            file.write_text("000123\n000124\n")
            paths = validation_set(root, None, {})
            stats = {"val_digest": image_digest(paths)}
            self.assertEqual(validation_set(root, None, stats), paths)
            with self.assertRaisesRegex(ValueError, "overlap"):
                validation_set(root, None, stats, ["000123"])
            with self.assertRaisesRegex(ValueError, "development models"):
                validation_set(root, None, {"fit_splits": ["VOC2007/trainval"]})
            with self.assertRaisesRegex(ValueError, "development models"):
                validation_set(root, None, {"evaluation_split": "VOC2007/train"})
            file.write_text("000124\n000125\n")
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                validation_set(root, None, stats)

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
