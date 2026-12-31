import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from recognition import ROOT, grid_boxes, scan, signature


class GiftWeightTest(unittest.TestCase):
    def test_timed_gift_with_damaged_initial(self):
        from recognition import small_gift_title, TitleIndex
        red = np.full((85,82,3),(151,95,40),np.uint8)
        green = np.full_like(red,(45,120,50))
        names = ['Огромный подарок','Большой подарок']
        titles = TitleIndex(names)
        words = ['обромныйподдрок']
        with patch('recognition.clock_score',return_value=.8):
            self.assertEqual(small_gift_title(red,words,titles),names[0])
            self.assertEqual(small_gift_title(green,['бопьшойподарок'],titles),names[1])
            self.assertFalse(small_gift_title(green,words,titles))
            self.assertFalse(small_gift_title(red,words,titles,clipped=True))
            self.assertFalse(small_gift_title(red,['обромныйподд'],titles))
            similar = TitleIndex(names+['Обромный подарок'])
            self.assertFalse(small_gift_title(red,words,similar))
        with patch('recognition.clock_score',return_value=0):
            self.assertFalse(small_gift_title(red,words,titles))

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

    def test_whole_kg_restores_only_missing_leading_one(self):
        from recognition import gift_quantity
        tile = np.zeros((76,148,3), dtype=np.uint8)
        with patch('recognition.read', side_effect=['28 кг','28']*5):
            self.assertEqual(gift_quantity(tile,None,None,counter=40),140)
            self.assertIsNone(gift_quantity(tile,None,None,counter=14))
            self.assertIsNone(gift_quantity(tile,None,None))

    def test_decimal_weight_cannot_override_independent_counter(self):
        from recognition import gift_quantity
        tile = np.zeros((68,133,3),np.uint8)
        # 5.4 kg => 27. Both readers can mistake a cleaned 5 for a 9
        # and agree on 9.4 kg => 47 even though the upper corner is clear.
        with patch('recognition.scaled_inventory_count',return_value=27):
            with patch('recognition.read',side_effect=['9.4 кг','94']*2):
                self.assertIsNone(gift_quantity(tile,None,None,counter=27))
            with patch('recognition.read',side_effect=['9.4 кг','94','5,4 кг','54']):
                self.assertEqual(gift_quantity(tile,None,None,counter=27),27)
        # Keep recovery when OCR dropped the leading digit.
        with patch('recognition.read',side_effect=['5.4 кг','54']):
            self.assertEqual(gift_quantity(tile,None,None,counter=7),27)

    def test_right_clipped_bag(self):
        with Image.open(ROOT/'tests/mixed.png') as image:
            bag = image.crop((2,89,76,165))
            tile = np.asarray(bag)
            name = 'Скромный подарок'
            samples = [(name,74/76,signature(tile),tile)]
            with patch('recognition.gift_quantity',return_value=11), \
                 patch('recognition.count',return_value=None), \
                 patch('recognition.mail_count',return_value=None):
                stacks = scan(bag.crop((0,0,66,76)),{},samples,single=True)
            self.assertEqual([(s.name,s.qty) for s in stacks],[(name,11)])

    def test_whole_kg_needs_counter_evidence(self):
        from recognition import gift_quantity
        tile = np.zeros((76,148,3), dtype=np.uint8)
        tile[6:16,120:126] = tile[6:16,128:134] = 220
        for kg, counter, raw, expected in [(2,None,'10',10),(81,5,'405x',405),
                                           (81,5,'5x',None)]:
            with self.subTest(raw=raw), patch('recognition.read',
                    side_effect=[f'{kg} кг',str(kg),raw,raw]*2):
                self.assertEqual(gift_quantity(tile,None,None,counter=counter),expected)

    def test_gift_needs_more_than_colour(self):
        from recognition import cv, timed_gift_shape
        tile = np.full((76,148,3),33,np.uint8)
        tile[20:53,24:124] = (70,111,113)
        gift = 'обычныйподарок'
        self.assertFalse(timed_gift_shape(tile,gift))
        cv.circle(tile,(136,64),6,(161,195,220),2)
        self.assertFalse(timed_gift_shape(tile,gift))
        tile[12:22,61:65] = (160,128,40)
        self.assertTrue(timed_gift_shape(tile,gift))
