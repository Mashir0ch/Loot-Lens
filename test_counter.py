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

    def test_outline_counter_at_multiple_scales(self):
        from PIL import ImageDraw
        from recognition import outline_count
        # Independently drawn narrow digits. Losing the first 4 changes
        # a stack of 405 into 5, even though OCR can be confident in the 5.
        image = Image.new("RGB",(74,76),"#222121")
        pen = ImageDraw.Draw(image)
        pen.line((43,16,43,6,37,13,44,13),fill="#eeeeee")
        pen.line((46,7,47,6,52,6,53,7,53,15,52,16,47,16,46,15,46,7),fill="#eeeeee")
        pen.line((62,6,55,6,55,11,61,11,62,12,62,15,61,16,56,16,55,15),fill="#eeeeee")
        self.assertIsNone(outline_count(np.asarray(image),76))
        pen.line((64,9,71,16),fill="white")
        pen.line((71,9,64,16),fill="white")
        for scale in (.75,1,1.25,1.5,2):
            with self.subTest(scale=scale):
                pic = np.asarray(image.resize(tuple(round(x*scale) for x in image.size)))
                self.assertEqual(outline_count(pic,len(pic))[0],405)

    def test_ambiguous_outline_cannot_replace_confident_ocr(self):
        from recognition import inventory_quantity
        from unittest.mock import patch
        tile = np.zeros((76,74,3),np.uint8)
        with patch('recognition.outline_count',return_value=(18,.8)), \
                patch('recognition.count',return_value=16):
            self.assertEqual(inventory_quantity(tile,None,76,False),(16,False))


if __name__ == '__main__':
    unittest.main()
