import tokenize
import unittest
from pathlib import Path

from demo import TrackHistory
from vision import match, range_metres


class SourceStyleTests(unittest.TestCase):
    def test_application_sources_have_no_comments(self):
        root = Path(__file__).resolve().parent
        for path in sorted(root.glob("*.py")):
            with self.subTest(source=path.name), path.open("rb") as source:
                comments = [
                    item.start
                    for item in tokenize.tokenize(source.readline)
                    if item.type == tokenize.COMMENT
                ]
                self.assertEqual(comments, [])


class DetectionTests(unittest.TestCase):
    def test_duplicate_detection_is_a_false_positive(self):
        box = [1, 2, 11, 32]
        pairs, missed = match([(0.4, box), (0.8, box)], [box])
        self.assertEqual([item[2] for item in pairs], [0, None])
        self.assertEqual(missed, [])

    def test_empty_predictions_preserve_misses(self):
        self.assertEqual(match([], [[0, 0, 10, 20]]), ([], [0]))

    def test_image_resize_preserves_range(self):
        distance = range_metres([0, 0, 10, 40], 1280)
        self.assertAlmostEqual(distance, range_metres([0, 0, 5, 20], 640))
        self.assertAlmostEqual(distance, 27.2)

    def test_confirmation_resets_after_a_missed_frame(self):
        track = TrackHistory(3)
        detection = [(0.7, [2, 2, 20, 42])]
        self.assertIsNone(track.update(detection)[0][3])
        track.update(detection)
        self.assertIsNotNone(track.update(detection)[0][3])
        track.update([])
        self.assertIsNone(track.update(detection)[0][3])


if __name__ == "__main__":
    unittest.main()
