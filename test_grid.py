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

    def test_two_panels_at_fractional_scales(self):
        from PIL import Image
        from recognition import inventory_panels, cv, reading_order
        image = np.full((420,980,3),40,np.uint8)
        expected = [(28,39,148,152),(530,39,74,76),(176,115,74,152),(250,191,74,76)]
        for left in (28,530):
            for i in range(6):
                for j in range(4):
                    x,y = left+i*74,39+j*76
                    image[y:y+77,x:x+75] = 0
                    image[y+1:y+76,x+1:x+74] = 34
        for x,y,w,h in expected:
            image[y+1:y+h,x+1:x+w] = 34
            image[y+12:y+h-12,x+16:x+w-16] = (120,85,58)
            image[y+h-1,x+4:x+w-4] = (185,50,45)
            image[y+6:y+16,x+w-17:x+w-5] = 220
        image[8:22,32:160] = 182  # toolbar
        for scale in (.67,.8,1,1.25,1.5,2):
            with self.subTest(scale=scale):
                size = tuple(round(n*scale) for n in image.shape[1::-1])
                a = np.asarray(Image.fromarray(image).resize(size))
                panels = list(inventory_panels(a,cv.cvtColor(a,cv.COLOR_RGB2GRAY)))
                self.assertEqual(len(panels),2)
                boxes = reading_order([b for panel,_ in panels for b in panel])
                np.testing.assert_allclose(boxes,np.array(expected)*scale,atol=3)

    def test_centered_catalogue_artwork(self):
        from recognition import icon_index, identify_icon, cv
        names,icons,_ = icon_index()
        for name in ('Военная аптечка','Охотничья пуля 12 калибра'):
            icon = icons[names.index(name)]
            for size in (60,76,114,152):
                with self.subTest(name=name,size=size):
                    tile = np.full((size,size,3),33,np.uint8)
                    pad = round(size*.18)
                    tile[pad:-pad,pad:-pad] = cv.resize(icon,(size-2*pad,size-2*pad))
                    self.assertEqual(identify_icon(tile,mail=True)[0],name)


if __name__ == '__main__':
    unittest.main()
