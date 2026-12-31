import unittest
import numpy as np
from PIL import Image, ImageDraw
from recognition import ROOT, PyTessBaseAPI, mail_count
def sample(q):
 im=Image.new('RGB',(74,76),'#222121')
 d=ImageDraw.Draw(im)
 x=66-9*len(str(q))
 for n in str(q):
  if n=='1': pts=[(1,4),(4,1),(4,11)]
  elif n=='6': pts=[(7,2),(6,1),(1,1),(0,2),(0,10),(1,11),(6,11),(7,10),(7,7),(6,6),(0,6)]
  elif n=='4': pts=[(6,11),(6,1),(0,8),(7,8)]
  elif n=='2': pts=[(0,2),(1,1),(6,1),(7,2),(7,4),(1,7),(0,8),(0,11),(7,11)]
  elif n=='8': pts=[(1,6),(0,5),(0,2),(1,1),(6,1),(7,2),(7,5),(6,6),(1,6),(0,7),(0,10),(1,11),(6,11),(7,10),(7,7),(6,6)]
  d.line([(x+i,56+j) for i,j in pts],fill='#eeeeee')
  x+=9
 x=58-9*len(str(q))
 d.line((x,60,x+6,67),'white');d.line((x+6,60,x,67),'white')
 return im

class MailTest(unittest.TestCase):
    def test_joined_mail_prefix_requires_independent_digits(self):
        from recognition import verify_mail_prefix, mail_digits
        from tools.ocr_benchmark import counter
        from unittest.mock import patch
        for qty in (1,4,11,14,41,44,141):
            tile = Image.new('RGB',(74,76),(34,32,31))
            counter(tile,qty,True)
            image = Image.new('RGB',(408,170),'#111010')
            image.paste(tile,(244,7))
            tile = np.asarray(image.resize((424,177)))[7:86,254:330]
            with self.subTest(qty=qty):
                self.assertEqual(verify_mail_prefix(tile,qty),qty)
                if qty==41:
                    band = tile[55:76,5:74]
                    mask = (band.min(2)>95)&(np.ptp(band,axis=2)<42)
                    self.assertEqual(mail_digits(band,mask,None,stems_only=True),1)
                    self.assertEqual(verify_mail_prefix(tile,1),41)
                    with patch('recognition.raster_digits',return_value=None):
                        self.assertEqual(verify_mail_prefix(tile,1),1)
                    self.assertEqual(verify_mail_prefix(tile,4),4)

    def test_faint_crossbar_preserves_four_without_promoting_one(self):
        from recognition import mail_digits
        from unittest.mock import Mock, patch
        # OCR can give 45 for both readings. Only the 4 has a faint
        # horizontal stroke that disappears from the strict mask.
        for bar,expected in ((True,45),(False,15)):
            band = Image.new('RGB',(32,16),'#222121')
            pen = ImageDraw.Draw(band)
            pen.line((1,5,6,11),'white')
            pen.line((6,5,1,11),'white')
            pen.line([(9,7),(14,2),(14,11)],'white')
            if bar:
                pen.line((8,9,16,9),'#808080')
                pen.point((14,9),'white')
            pen.line([(25,2),(19,2),(19,6),(25,6),(25,11),(19,11)],'white')
            raw = np.asarray(band)
            with patch('recognition.read',return_value='45'):
                self.assertEqual(mail_digits(raw,raw.min(2)>148,Mock()),expected)

    def test_single_mail_needs_two_vertical_ribbons_and_bow(self):
        from recognition import mail_gift_set
        tile = np.full((76,74,3),32,np.uint8)
        tile[28:56,17:57] = (92,92,88)
        hints = {(0,0,74,76):'Большой подарок'}
        teal = (43,68,66)
        tile[28:55,26:30] = teal
        tile[28:55,49:53] = teal
        self.assertFalse(mail_gift_set(tile,hints))
        tile[19:28,33:40] = teal
        self.assertTrue(mail_gift_set(tile,hints))
        tile[28:55,49:53] = (92,92,88)
        self.assertFalse(mail_gift_set(tile,hints))

    def test_wrapped_mail_keeps_both_outer_columns(self):
        from recognition import wrapped_mail
        from tools.ocr_benchmark import counter
        expected = [500,500,500,500,500,486,500,500,500,500,500,496,500,500,
                    500,500,500,500,500,500,18]
        image = Image.new('RGB',(565,248),'#101010')
        for i,qty in enumerate(expected):
            tile = Image.new('RGB',(74,76),'#222121')
            counter(tile,qty,True)
            image.paste(tile,(11+round(78.67*(i%7)),4+81*(i//7)))
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            mail = wrapped_mail(np.asarray(image),[None]*15,engine)
            self.assertEqual(list(mail.values()),expected)
            self.assertEqual(wrapped_mail(np.asarray(image),list(mail),engine),{})

    def test_ribbons_need_both_a_bow_and_a_tall_box(self):
        from recognition import gift_ribbon
        tile = np.full((76,74,3),33,np.uint8)
        tile[28:55,17:57] = (95,36,31)
        tile[28:55,34:39] = (134,97,26)
        self.assertFalse(gift_ribbon(tile,'Огромный подарок'))
        tile[18:28,30:43] = (134,97,26)
        self.assertTrue(gift_ribbon(tile,'Огромный подарок'))
        self.assertFalse(gift_ribbon(tile,'Большой подарок'))
        tile[40:] = 33
        self.assertFalse(gift_ribbon(tile,'Огромный подарок'))

    def test_unrelated_attachment_vetoes_colour_group(self):
        from recognition import mail_gift_set
        im = np.full((76, 74*6, 3), 33, np.uint8)
        kinds = ['Маленький подарок', 'Огромный подарок', 'Огромный подарок',
                 'Большой подарок', 'Маленький подарок', None]
        hints = {(i*74, 0, 74, 76): hint for i, hint in enumerate(kinds)}
        for i in (1, 2, 3):
            im[18:56, 74*i+20:74*i+54] = (120, 72, 50)
        self.assertFalse(mail_gift_set(im, hints))
        hints.pop((370, 0, 74, 76))
        self.assertTrue(mail_gift_set(im, hints))
        im[18:56, 94:128] = 33
        self.assertFalse(mail_gift_set(im, hints))

    def test_prefix_and_thin_digits(self):
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for n in (1, 11, 16, 4, 41, 2, 8, 28, 88, 228):
                for scale in (.8, 1, 1.25, 1.5, 2):
                    with self.subTest(n=n, scale=scale):
                        tile = sample(n).resize((int(74*scale), int(76*scale)))
                        self.assertEqual(mail_count(np.asarray(tile), engine), n)


class AttachmentsTest(unittest.TestCase):
    def test_attachment_row_with_surrounding_ui(self):
        from recognition import scan
        image = Image.new("RGB",(650,216),"#141312")
        draw = ImageDraw.Draw(image)
        # Another square panel and a long header in the same selection.
        draw.rectangle((8,8,197,197),fill="#222121",outline="white")
        draw.rectangle((211,25,630,58),fill="#222121",outline="#cccccc")
        for i,colour in enumerate(("#59665b","#701815","#43697a","#c19e7f","#7d5d35")):
            x = 216+79*i
            draw.rectangle((x,80,x+73,155),fill="#222121",outline="#393837")
            height = 9 if i in (2,4) else 21
            draw.rectangle((x+22,118-height,x+52,118+height),fill=colour)
            if i==0:
                draw.rectangle((x+22,99,x+49,108),fill="#a2a19a")
            # x49, independent of the recognizer's glyph table.
            draw.line((x+41,140,x+47,147),fill="white")
            draw.line((x+47,140,x+41,147),fill="white")
            draw.line((x+55,147,x+55,137,x+49,144,x+56,144),fill="#eeeeee")
            draw.line((x+58,146,x+59,147,x+64,147,x+65,146,x+65,138,x+64,137,
                       x+59,137,x+58,138,x+58,141,x+59,142,x+65,142),fill="#eeeeee")
        expected = [(n+' подарок',49) for n in
                    ('Большой','Огромный','Обычный','Скромный','Маленький')]
        for scale in (.8,1,1.25,1.5,2):
            with self.subTest(scale=scale):
                pic = image.resize(tuple(round(x*scale) for x in image.size))
                self.assertEqual([(s.name,s.qty) for s in scan(pic,{},[])],expected)

    def test_single_wrapped_attachment(self):
        from recognition import scan
        image = Image.new("RGB",(405,180),"#111010")
        for (x,y),qty in zip([(8,6),(87,6),(166,6),(8,87)],(16,11,4,28)):
            image.paste(sample(qty),(x,y))
        # A detached square elsewhere in the UI is not a continuation.
        image.paste(sample(41),(310,94))
        for scale in (.8,1,1.5):
            with self.subTest(scale=scale):
                pic = image.resize(tuple(round(x*scale) for x in image.size))
                self.assertEqual([s.qty for s in scan(pic,{},[])],[16,11,4,28])

    def test_mixed_mail_uses_catalogue_before_colour(self):
        from recognition import icon_index, scan
        names,icons,_ = icon_index()
        sheet = Image.new('RGB',(405,92),'#111010')
        items = [('Военная аптечка',12),('Медь',2),('Латунь',6),
                 ('Охотничья пуля 12 калибра',11),('Антирад Б-191',4)]
        for j,(name,qty) in enumerate(items):
            tile = sample(qty)
            art = Image.fromarray(icons[names.index(name)]).resize((44,44))
            tile.paste(art,(15,13))
            sheet.paste(tile,(8+79*j,8))
        for scale in (.67,.8,1,1.25,1.5,2):
            with self.subTest(scale=scale):
                image = sheet.resize(tuple(round(k*scale) for k in sheet.size))
                self.assertEqual([(s.name,s.qty) for s in scan(image,{},[])],items)
