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
    def test_prefix_and_thin_digits(self):
        with PyTessBaseAPI(path=str(ROOT/'tessdata'),lang='eng') as engine:
            engine.SetVariable('tessedit_char_whitelist','0123456789xX')
            for n in (1, 11, 16, 4, 41, 2, 8, 28, 88, 228):
                for scale in (.8, 1, 1.25, 1.5, 2):
                    with self.subTest(n=n, scale=scale):
                        tile = sample(n).resize((int(74*scale), int(76*scale)))
                        self.assertEqual(mail_count(np.asarray(tile), engine), n)
