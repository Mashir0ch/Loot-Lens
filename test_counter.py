"""Synthetic inventory cards with a pale, angled fold beside the stack size."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from tesserocr import PyTessBaseAPI

from recognition import ROOT, count, group_stacks, scan, signature

FIXTURES = Path(__file__).parent / 'tests'


class CounterTest(unittest.TestCase):
    def test_artwork_and_leading_digits(self):
        with Image.open(FIXTURES/'quantities.png') as sheet, \
                PyTessBaseAPI(path=str(ROOT/'tessdata'), lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist', '0123456789xX')
            for i, qty in enumerate((1, 1, 41, 11, 119, None)):
                card = sheet.crop((74*i, 0, 74*(i+1), 76))
                for scale in (1, 1.25, 1.5, 2):
                    with self.subTest(i=i, qty=qty, scale=scale):
                        tile = card.resize((int(74*scale), int(76*scale)))
                        self.assertEqual(count(np.asarray(tile), engine), qty)

    def test_learned_bag_in_mixed_grid(self):
        with Image.open(FIXTURES/'mixed.png') as image:
            bag = np.asarray(image.crop((2, 89, 76, 165)))
            name = 'Скромный подарок'
            samples = [(name, 74/76, signature(bag), bag)]
            stacks = scan(image, [name], samples)
        self.assertEqual(len(group_stacks(stacks)), 5)
        self.assertEqual(stacks[1].name, name)
        self.assertEqual([s.qty for s in stacks], [1, 1, 3, 7, 3])

    def test_percentages_and_quantities(self):
        from recognition import inventory_quantity
        with Image.open(FIXTURES/'slot-labels.png') as sheet, \
                PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for i,expected in enumerate(((1,True),(1,True),(80,False),(5,False),(13,False))):
                tile = sheet.crop((74*i,0,74*(i+1),76))
                for scale in (.8,1,1.5,2):
                    with self.subTest(i=i,scale=scale):
                        pic = np.asarray(tile.resize(tuple(round(x*scale) for x in tile.size)))
                        self.assertEqual(inventory_quantity(pic,engine,len(pic),True),expected)


if __name__ == '__main__':
    unittest.main()
