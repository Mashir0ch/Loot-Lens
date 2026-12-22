import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from recognition import ROOT, grid_boxes, scan, signature


class GiftWeightTest(unittest.TestCase):
    def test_bad_counter_on_learned_bag(self):
        with Image.open(ROOT/'tests/gift_row.png') as image:
            tiles = np.asarray(image)
            samples = []
            names = ['Обычный подарок', 'Маленький подарок', 'Скромный подарок']
            for name, (x,y,w,h) in zip(names,grid_boxes(tiles)):
                tile = tiles[y:y+h,x:x+w]
                samples.append((name,w/h,signature(tile),tile))
            with patch('recognition.count',side_effect=[5,4,4]):
                stacks = scan(image,{},samples)
            self.assertEqual([s.qty for s in stacks],[5,4,1])
            self.assertIn('По весу',stacks[-1].source)
