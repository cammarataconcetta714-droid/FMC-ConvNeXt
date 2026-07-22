"""Tests for sampling-point parsing and leakage-safe splitting."""

import unittest

from data_pipeline.sampling_point_split import (
    assert_sampling_point_isolation,
    extract_sampling_point_id,
    get_sampling_point_ids,
    split_train_val_test_by_sampling_point,
)


class DummyDataset:
    def __init__(self, filenames):
        self.filenames = filenames


class SamplingPointIdTests(unittest.TestCase):
    def test_supported_filename_patterns(self):
        cases = {
            "1-1.jpg": "1",
            "1_1.bmp": "1",
            "12-35.PNG": "12",
            "A_7.jpeg": "A",
        }
        for filename, expected in cases.items():
            with self.subTest(filename=filename):
                self.assertEqual(extract_sampling_point_id(filename), expected)

    def test_unsupported_separator_raises_value_error(self):
        with self.assertRaises(ValueError):
            extract_sampling_point_id("1.1.jpg")


class SamplingPointSplitTests(unittest.TestCase):
    def test_sampling_points_never_cross_subsets(self):
        filenames = [
            f"{point_id}-{image_id}.jpg"
            for point_id in range(1, 11)
            for image_id in range(1, 4)
        ]
        dataset = DummyDataset(filenames)
        train_idx, val_idx, test_idx, _, _, _ = split_train_val_test_by_sampling_point(
            dataset, test_ratio=0.2, val_ratio_in_dev=0.25, seed=42
        )
        self.assertTrue(assert_sampling_point_isolation(dataset, train_idx, val_idx, test_idx))

        point_ids = get_sampling_point_ids(dataset)
        train_points = {point_ids[index] for index in train_idx}
        val_points = {point_ids[index] for index in val_idx}
        test_points = {point_ids[index] for index in test_idx}
        self.assertTrue(train_points.isdisjoint(val_points))
        self.assertTrue(train_points.isdisjoint(test_points))
        self.assertTrue(val_points.isdisjoint(test_points))


if __name__ == "__main__":
    unittest.main()
