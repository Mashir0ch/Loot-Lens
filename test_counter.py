"""Synthetic inventory cards with a pale, angled fold beside the stack size."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from tesserocr import PyTessBaseAPI

from recognition import ROOT, count, group_stacks, scan, signature

FIXTURES = Path(__file__).parent / 'tests'


class CounterTest(unittest.TestCase):
    def test_weak_count_requires_a_whole_run(self):
        from recognition import complete_weak_count
        from tools.ocr_benchmark import counter
        for height in (55,76):
            for value in range(1,10):
                pic = Image.new('RGB',(74,76),(33,33,33))
                counter(pic,value,False)
                tile = np.asarray(pic.resize((round(height*74/76),height)))
                with self.subTest(height=height,value=value):
                    self.assertEqual(complete_weak_count(tile,height,value,value),value)
        for value,weak in [(119,9),(80,1),(12,2),(65,5)]:
            pic = Image.new('RGB',(74,76),(33,33,33))
            counter(pic,value,False)
            tile = np.asarray(pic)
            self.assertEqual(complete_weak_count(tile,76,weak,weak),value)
            self.assertEqual(complete_weak_count(tile[:,:-6],76,weak,weak),weak)
            self.assertEqual(complete_weak_count(tile[:,50:],76,weak,weak),weak)
            damaged = tile.copy()
            damaged[9:16,-10:-4] = 33
            self.assertEqual(complete_weak_count(damaged,76,weak,weak),weak)
        for value,weak in [(5,7),(9,1)]:
            pic = Image.new('RGB',(74,76),(33,33,33))
            counter(pic,value,False)
            self.assertIsNone(complete_weak_count(np.asarray(pic),76,weak,weak))

    def test_half_pitch_replacement_needs_divider_and_complete_strokes(self):
        from PIL import ImageDraw
        from recognition import half_pitch_counter
        from tools.ocr_benchmark import counter
        for cells in (1,2):
            for qty in (None,5,12,55,56,65,119):
                pic = Image.new('RGB',(74*cells,76*cells),(35,31,31))
                if qty:
                    counter(pic,qty,False)
                for divider in (False,True):
                    if divider:
                        y = round(11.5*cells)
                        ImageDraw.Draw(pic).line((4,y,pic.width-4,y),'#999999')
                    tile = np.asarray(pic.resize((99,102)))
                    expected = qty if cells==2 and divider and qty and qty>=10 else None
                    with self.subTest(cells=cells,divider=divider,qty=qty):
                        self.assertEqual(half_pitch_counter(tile,replacing=True),expected)

    def test_reduced_counter_rejects_a_lone_trailing_digit(self):
        from unittest.mock import patch
        from recognition import possible_leading_digit, icon_index, ITEMS
        from tools.ocr_benchmark import counter
        with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
            icon = icon_index()[1][data['ids'].tolist().index('lyo4j')]
        base = Image.fromarray(icon).resize((148,76))
        base.paste((52,52,52),(95,3,147,19))
        for q in (5,65,7,47,2,112):
            card = base.copy()
            counter(card,q,False)
            tile = card.resize((124,64))
            self.assertEqual(bool(possible_leading_digit(np.asarray(tile),64,q%10)),q>=10)
            if q in (5,65):
                with patch('recognition.inventory_quantity',return_value=(5,False)):
                    stacks = scan(tile,{},[])
                self.assertEqual([(s.name,s.qty) for s in stacks],
                                 [(ITEMS['lyo4j'],5 if q==5 else None)])
                with patch('recognition.inventory_quantity',return_value=(1,True)):
                    stacks = scan(tile,{},[])
                self.assertEqual(stacks[0].qty,1)

    def test_reduced_counter_on_bright_stripe(self):
        from recognition import native_count
        from tools.ocr_benchmark import counter
        from PIL import ImageDraw
        for scale in (.67,.72,.8,.86):
            for q in (None,1,2,12,47,119):
                t = Image.new('RGB',(148,152),(34,32,31))
                ImageDraw.Draw(t).rectangle((134,4,145,11),fill=(118,118,118))
                if q:
                    counter(t,q,False)
                a = np.asarray(t.resize(tuple(round(v*scale) for v in t.size)))
                with self.subTest(scale=scale,q=q):
                    self.assertEqual(native_count(a,round(76*scale),edges=True),
                                     q if q and q>=10 else None)
        with Image.open(FIXTURES/'slot-labels.png') as sheet:
            for i in (0,1):
                t = sheet.crop((74*i,0,74*(i+1),76))
                for h in (49,51,57,61,65):
                    a = np.asarray(t.resize((round(74*h/76),h)))
                    self.assertIsNone(native_count(a,h,edges=True))

    def test_intact_counter_overrides_false_percent_after_identification(self):
        from unittest.mock import patch
        from recognition import intact_stack_counter, icon_index, ITEMS
        from tools.ocr_benchmark import counter
        with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
            icon = icon_index()[1][data['ids'].tolist().index('lyo4j')]
        card = Image.fromarray(icon).resize((148,76))
        card.paste((165,165,165),(99,4,144,19))
        for q in (1,2,12,27,34,65,80,112):
            pic = card.copy()
            counter(pic,q,False)
            for crop in (0,3):
                tile = np.asarray(pic)[:, :148-crop]
                self.assertEqual(intact_stack_counter(tile,76),(q,False))
        self.assertIsNone(intact_stack_counter(np.asarray(card),76))
        partial = pic.copy()
        partial.paste(card.crop((113,11,121,16)),(113,11))
        self.assertEqual(intact_stack_counter(np.asarray(partial),76),(None,False))
        pic.paste(card.crop((113,7,121,12)),(113,7))
        self.assertEqual(intact_stack_counter(np.asarray(pic),76),(None,False))
        with Image.open(FIXTURES/'slot-labels.png') as sheet:
            for i in (0,1):
                self.assertIsNone(intact_stack_counter(np.asarray(sheet)[:,74*i:74*(i+1)],76))
        # Isolate the last decision from variations in Tesseract versions.
        counter(card,34,False)
        with patch('recognition.inventory_quantity',return_value=(1,True)):
            stacks = scan(card,{},[])
        self.assertEqual([(s.name,s.qty) for s in stacks],[(ITEMS['lyo4j'],34)])
        self.assertNotIn('Прочность',stacks[0].source)

    def test_small_gift_weight_needs_decimal_and_matching_digit(self):
        from PIL import ImageDraw
        from recognition import confirms_gift_weight
        from tools.ocr_benchmark import counter
        for quantity,fraction in ((6,2),(7,4)):
            pic = Image.new('RGB',(148,76),(34,32,31))
            counter(pic,quantity,False)
            draw = ImageDraw.Draw(pic)
            draw.line([(7,61),(9,59),(9,67)],'#cccccc')
            points = ([(0,1),(1,0),(5,0),(6,1),(6,2),(1,5),(0,6),(0,8),(6,8)]
                      if fraction==2 else [(5,8),(5,0),(0,6),(6,6)])
            draw.line([(18+x,59+y) for x,y in points],'#cccccc')
            draw.text((27,57),'kr',fill='#cccccc')
            for decimal in (False,True):
                if decimal:
                    draw.point((14,67),'#cccccc')
                tile = np.asarray(pic.resize((99,51)))
                self.assertEqual(bool(confirms_gift_weight(tile,3/.67,quantity)),decimal)
                self.assertFalse(confirms_gift_weight(tile,3/.67,13-quantity))

    def test_half_pitch_requires_small_complete_run(self):
        from recognition import half_pitch_counter
        from tools.ocr_benchmark import counter
        for cells in (1,2):
            for qty in (None,1,6,12,27,47,56,65,80,119):
                pic = Image.new('RGB',(74*cells,76*cells),(35,31,31))
                if qty:
                    counter(pic,qty,False)
                for width in (99,118):
                    tile = np.asarray(pic.resize((width,round(width*76/74))))
                    expected = qty if cells==2 and qty and qty>=10 else None
                    self.assertEqual(half_pitch_counter(tile),expected,(width,cells,qty))

    def test_small_gift_digit_never_shortens_a_run(self):
        from recognition import small_gift_digit
        from tools.ocr_benchmark import counter
        hits = 0
        for q in (1,2,3,4,5,6,7,8,9,12,16,27,41,47,65,80,115):
            im = Image.new('RGB',(148,76),(34,32,31))
            counter(im,q,False)
            for scale in (.5,.54,.67,.8):
                t = np.asarray(im.resize(tuple(round(k*scale) for k in im.size)))
                value = small_gift_digit(t,scale*76)
                if q>=10:
                    self.assertIsNone(value)
                elif value:
                    self.assertEqual(value,q)
                    hits += 1
        self.assertGreater(hits,0)

    def test_contrast_readings_must_agree(self):
        from unittest.mock import patch
        from recognition import contrast_native_count
        t = np.full((51,50,3),100,np.uint8)
        for pair,expected in [((47,47),47), ((47,1),None), ((27,None),None)]:
            with patch('recognition.native_count',side_effect=pair):
                self.assertEqual(contrast_native_count(t,51),expected)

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

    def test_small_antialiased_stack(self):
        from PIL import ImageDraw
        from recognition import scaled_inventory_count
        # Draw at 4x with independent stroke coordinates. The multiplication
        # sign shares the baseline but is shorter than the two digits.
        image = Image.new('RGB',(148*4,76*4),'#222121')
        pen = ImageDraw.Draw(image)
        def stroke(coords):
            pen.line([(x+4*123,y+4*7) for x,y in coords],fill='#dddddd',width=4)
        stroke([(0,8),(0,3),(3,0),(20,0),(23,3),(23,13),(20,16),(10,16),
                (20,16),(23,19),(23,29),(20,32),(3,32),(0,29),(0,24)])
        stroke([(52,32),(52,0),(32,22),(55,22)])
        self.assertIsNone(scaled_inventory_count(np.asarray(image),304))
        stroke([(66,9),(83,32)])
        stroke([(83,9),(66,32)])
        for factor in (.75,1,1.25,1.5,2):
            with self.subTest(factor=factor):
                tile = np.asarray(image.resize((round(148*factor),round(76*factor))))
                self.assertEqual(scaled_inventory_count(tile,len(tile)),34)

    def test_percent_rechecked_on_a_small_card(self):
        from unittest.mock import Mock, patch
        from recognition import has_durability
        tile = np.full((51,99,3),32,np.uint8)
        tile[4:11,80:96] = 195
        digits = Mock()
        for retry,expected in [('13x',False),('13%',True),('',True)]:
            digits.MeanTextConf.side_effect = [80,94]
            with self.subTest(retry=retry), patch('recognition.read',side_effect=['13%',retry]):
                self.assertEqual(has_durability(tile,digits,51),expected)

    def test_pixel_aligned_five_and_six(self):
        from PIL import ImageDraw
        from recognition import inventory_quantity
        # The lower-left gap distinguishes a 5 from a 6 at this size.
        paths = {
            '5': [(6,0),(0,0),(0,4),(5,4),(6,5),(6,7),(5,8),(1,8),(0,7)],
            '6': [(6,1),(5,0),(1,0),(0,1),(0,7),(1,8),(5,8),(6,7),(6,5),(5,4),(0,4)],
        }
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for qty in (5,6,56,65):
                pic = Image.new('RGB',(74,76),'#222121')
                draw = ImageDraw.Draw(pic)
                draw.line((64,9,69,15),'white')
                draw.line((69,9,64,15),'white')
                for i,d in enumerate(reversed(str(qty))):
                    draw.line([(55-8*i+x,7+y) for x,y in paths[d]],'#eeeeee')
                for scale in (.67,.8,1,1.25,1.5,2):
                    with self.subTest(qty=qty,scale=scale):
                        tile = np.asarray(pic.resize(tuple(round(x*scale) for x in pic.size)))
                        self.assertEqual(inventory_quantity(tile,engine,len(tile),True),(qty,False))

    def test_native_counter_at_fractional_offsets(self):
        from recognition import native_count, mail_count
        from tools.ocr_benchmark import counter
        for mail in (False, True):
            for qty in (2, 5, 6, 12, 47, 65, 80, 115):
                tile = Image.new('RGB', (74, 76), (34, 32, 31))
                counter(tile, qty, mail)
                for pad in (0, 3, 7):
                    with self.subTest(mail=mail, qty=qty, pad=pad):
                        frame = Image.new('RGB', (74+2*pad, 76+2*pad), (22, 22, 22))
                        frame.paste(tile, (pad, pad))
                        pic = frame.resize(tuple(round(k*.67) for k in frame.size))
                        edge = round(pad*.67)
                        a = np.asarray(pic.crop((edge, edge, pic.width-edge, pic.height-edge)))
                        # Single digits remain delegated to the original reader.
                        self.assertEqual(native_count(a, None if mail else len(a)),
                                         qty if qty>=10 else None)

        # At this phase the old fallback took the final two strokes for a 3.
        frame = Image.new('RGB', (92, 94), (22, 22, 22))
        tile = Image.new('RGB', (74, 76), (34, 32, 31))
        counter(tile, 65, True)
        frame.paste(tile, (9, 9))
        crop = np.asarray(frame.resize((66, 68)).crop((6, 6, 60, 62)))
        with PyTessBaseAPI(path=str(ROOT/'tessdata'), lang='eng') as digits:
            digits.SetVariable('tessedit_char_whitelist', '0123456789xX')
            self.assertEqual(mail_count(crop, digits), 65)

    def test_reduced_counter_alignment(self):
        from recognition import inventory_quantity, mail_count
        from tools.ocr_benchmark import counter
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for mail in (False,True):
                for qty in (2,12,5,6,56,65,80,119):
                    with self.subTest(mail=mail,qty=qty):
                        image = Image.new('RGB',(74,76),'#22201f')
                        counter(image,qty,mail)
                        tile = np.asarray(image.resize((50,51)))
                        if mail:
                            self.assertEqual(mail_count(tile,engine),qty)
                        else:
                            self.assertEqual(inventory_quantity(tile,engine,51,True),(qty,False))

    def test_counters_over_coloured_edges(self):
        from PIL import ImageDraw
        from recognition import inventory_quantity, mail_count
        from tools.ocr_benchmark import BACKGROUND, counter
        # Resize the entire card after drawing. Partial coverage by the
        # sprite changes individual strokes, including the leading 1.
        examples = [(False,80,(90,60,40),49,'rectangle'),
                    (True,65,(70,90,115),55,'ellipse'),
                    (False,6,(170,125,92),67,'rectangle'),
                    (True,12,(128,128,128),49,'rectangle'),
                    (False,12,(120,120,125),63,'ellipse'),
                    (False,5,(70,90,115),65,'rectangle')]
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for mail,qty,colour,right,shape in examples:
                with self.subTest(mail=mail,qty=qty):
                    image = Image.new('RGB',(74,76),BACKGROUND)
                    draw = ImageDraw.Draw(image)
                    getattr(draw,shape)((7,11 if mail else 5,right,61 if mail else 65),colour)
                    counter(image,qty,mail)
                    tile = np.asarray(image.resize((50,51)))
                    if mail:
                        self.assertEqual(mail_count(tile,engine),qty)
                    else:
                        self.assertEqual(inventory_quantity(tile,engine,51,True),(qty,False))

    def test_reduced_percent_is_not_a_stack(self):
        from PIL import ImageDraw
        from recognition import inventory_quantity, raster_count
        from tools.ocr_benchmark import counter
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for value in (5,15,16,94,100):
                image = Image.new('RGB',(74,76),'#22201f')
                counter(image,value,False)
                draw = ImageDraw.Draw(image)
                draw.rectangle((64,5,73,23),fill='#22201f')
                self.assertIsNone(raster_count(np.asarray(image.resize((50,51))),51))
                draw.line((64,15,70,7),'white')
                draw.ellipse((64,7,66,9),outline='white')
                draw.ellipse((68,13,70,15),outline='white')
                tile = np.asarray(image.resize((50,51)))
                with self.subTest(value=value):
                    self.assertIsNone(raster_count(tile,51))
                    self.assertEqual(inventory_quantity(tile,engine,51,True),(1,True))


if __name__ == '__main__':
    unittest.main()
