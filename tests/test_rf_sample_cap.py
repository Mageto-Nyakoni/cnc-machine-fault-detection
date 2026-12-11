"""Check that sample-cap selection cannot mix windows from one recording."""

import unittest

import pandas as pd

from utils.rf_sample_cap import compare_sample_caps


class SampleCapTests(unittest.TestCase):
    def test_candidates_share_folds_and_all_training_recordings_are_validated_once(self):
        train = pd.DataFrame([
            {"source_file": f"{label}-{file}", "process": label, "feature": label + window / 10}
            for label in range(3)
            for file in range(9)
            for window in range(2)
        ])
        summary, scores, membership = compare_sample_caps(
            train, ["feature"], sample_caps={"8": 8, "100%": None}, progress=None,
        )
        self.assertEqual(len(scores), 6)
        self.assertEqual(membership.source_file.nunique(), 27)
        self.assertEqual(len(membership), 27)
        self.assertEqual(set(membership.validation_fold), {1, 2, 3})
        counts = ["train_windows", "validation_windows", "train_recordings", "validation_recordings"]
        pd.testing.assert_frame_equal(
            scores.loc[scores.setting == "8", counts].reset_index(drop=True),
            scores.loc[scores.setting == "100%", counts].reset_index(drop=True),
        )
        self.assertEqual(summary.iloc[0].change_pp, 0)
        self.assertTrue(scores.macro_f1.between(0, 1).all())

    def test_missing_class_in_a_fold_stops_before_fitting(self):
        train = pd.DataFrame({
            "source_file": ["a", "b", "c", "d", "e", "f"],
            "process": [0, 0, 0, 0, 0, 1],
            "feature": range(6),
        })
        with self.assertWarns(UserWarning):
            with self.assertRaisesRegex(ValueError, "lacks a class"):
                compare_sample_caps(train, ["feature"], progress=None)


if __name__ == "__main__":
    unittest.main()
