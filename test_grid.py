"""Regression tests for adjacent cards spanning different slots."""
import unittest
import numpy as np
from recognition import grid_boxes


class InventoryGridTest(unittest.TestCase):
    def test_partial_dividers(self):
        image = np.full((408, 368, 3), 34, np.uint8)
        for x in range(-41, 368, 74):
            if x >= 0:
                image[:, x] = 0
            for y in range(51, 408, 76):
                image[y, max(0, x + 4):x + 71] = 0

        expected = [(107, 51, 148, 76), (33, 127, 148, 152),
                    (181, 127, 148, 152), (181, 279, 148, 76)]
        for x, y, w, h in expected:
            image[y+1:y+h, x+1:x+w] = 34
            image[y+12:y+h-12, x+18:x+w-18] = 121
            image[y+h, x+4:x+w-4] = 178

        for left, top, right, bottom in [(0, 0, 368, 408), (33, 51, 329, 355)]:
            with self.subTest(left=left, top=top):
                self.assertEqual(grid_boxes(image[top:bottom, left:right]),
                                 [(x-left, y-top, w, h) for x, y, w, h in expected])


if __name__ == '__main__':
    unittest.main()
