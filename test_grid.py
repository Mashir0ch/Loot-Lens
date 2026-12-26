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


    def test_wide_card_over_empty_row(self):
        from recognition import recover_wide_cards, split_wide_cards
        image = np.full((152,148,3),34,np.uint8)
        image[75,4:-4] = 180
        image[6:16,120:126] = image[6:16,128:134] = 220
        image[60:70,8:20] = 220
        card = (0,0,148,76)
        self.assertEqual(split_wide_cards(image,(0,0,148,152)),[card])
        self.assertEqual(recover_wide_cards(image,[],[card]),[card])
        self.assertEqual(recover_wide_cards(image,[card],[card]),[card])

    def test_header_above_category_rule(self):
        from recognition import inventory_toolbar
        image = np.full((182,317,3),52,np.uint8)
        image[:10,24:67:2] = 210
        image[23:28] = 31
        header = (12,0,148,28)
        self.assertTrue(inventory_toolbar(image,header,[header,(12,51,148,129)]))


    def test_wide_above_item_and_lock(self):
        from recognition import split_wide_cards
        image = np.full((176,148,3),34,np.uint8)
        image[81,4:-4] = 180
        image[12:22,120:126] = image[12:22,128:134] = 220
        image[82:158,74] = 0
        image[110:128,105:116] = 102
        image[92:104,54:67] = 220
        for top in (6,48):
            self.assertEqual(split_wide_cards(image,(0,top,148,176-top)),
                             [(0,6,148,76),(0,82,74,76)])


if __name__ == '__main__':
    unittest.main()
