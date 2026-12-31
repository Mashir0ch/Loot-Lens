"""Regression tests for adjacent cards spanning different slots."""
import unittest
import numpy as np
from recognition import grid_boxes


class InventoryGridTest(unittest.TestCase):
    def test_independent_panel_pitch(self):
        from recognition import inventory_panels, measured_rows, cv
        for dx,dy,cols,rows,trim in [(60,56,5,4,0),(66,74,6,5,4)]:
            pad = 10-trim
            im = np.full((2*pad+rows*dy,2*pad+cols*dx,3),45,np.uint8)
            im[pad:-pad+1,pad:-pad+1] = 0
            expected = []
            for i in range(cols):
                for j in range(rows):
                    if (i,j) in ((2,0),(3,2)):
                        continue
                    x,y = pad+i*dx,pad+j*dy
                    w = dx*2 if (i,j)==(1,0) else dx
                    h = dy*2 if (i,j)==(3,1) else dy
                    im[y+1:y+h,x+1:x+w] = 34
                    im[y+12:y+h-10,x+12:x+w-14] = (99,72,40)
                    im[y+6:y+15,x+w-17:x+w-5] = 220
                    expected.append((x,y,w,h))
            panels = list(inventory_panels(im,cv.cvtColor(im,cv.COLOR_RGB2GRAY)))
            self.assertEqual(len(panels),1)
            self.assertEqual(sorted(panels[0][0]),sorted(expected))
            self.assertEqual(panels[0][1],dy)
        stripes = np.full((260,340,3),42,np.uint8)
        stripes[10::56] = 0
        self.assertFalse(list(inventory_panels(stripes,stripes[:,:,0])))
        support = np.zeros(245)
        support[[10,66,94,122,178,234]] = 1
        self.assertIsNone(measured_rows(support,10,234,60))
        support[[94,234]] = 0
        self.assertIsNone(measured_rows(support,10,234,60))

    def test_shortlist_maps_are_immutable(self):
        from recognition import shortlist_maps, icon_shortlist
        for mail in (False,True):
            for titled in (False,True):
                maps = shortlist_maps(mail,titled)
                self.assertTrue(all(not arr.flags.writeable for arr in maps))
                _,poses = icon_shortlist(np.zeros((64,64,3),np.uint8),mail,titled)
                self.assertFalse(np.shares_memory(poses,maps[0]))
                self.assertTrue(poses.flags.writeable)

    def test_reduced_cell_requires_full_grid_slot(self):
        from recognition import complete_small_cell
        shape = (120,168,3)
        def intact(box,other=(57,4,53,55)):
            return complete_small_cell(box,shape,[([box,other,(110,4,53,55)],54.6)])
        self.assertTrue(intact((4,4,53,55)))
        self.assertTrue(intact((4,4,106,55),(4,59,106,55)))
        self.assertFalse(intact((0,4,53,55),(53,4,53,55)))
        self.assertFalse(intact((4,4,50,55),(54,4,53,55)))
        self.assertFalse(intact((4,4,53,55),(59,4,53,55)))
        self.assertFalse(intact((4,4,53,55),(57,5,53,54)))

    def test_small_cell_proof_before_count(self):
        from unittest.mock import Mock, patch
        from recognition import identify_icon
        tile = np.zeros((55,53,3),np.uint8)
        for projected,result in [({'A':.99,'B':.8},'A'),({'A':.99,'B':.97},''),({'B':.99},'')]:
            def flexible(tile,mail,*,proof):
                proof.update(projected)
                return {'A':.99,'B':.8},True
            confirm = Mock(return_value=False)
            with patch('recognition.icon_scores',return_value={}), \
                    patch('recognition.icon_index',return_value=(['A','B'],None,None)), \
                    patch('recognition.aspect_check',side_effect=flexible), \
                    patch('recognition.central_icon_scores',return_value={}):
                name,_ = identify_icon(tile,aligned={'A':.93,'B':.8},
                                       confirmed_counter=confirm,complete_cell=True)
                self.assertEqual(name,result)
                if result:
                    confirm.assert_not_called()

    def test_local_inventory_evidence(self):
        from PIL import Image
        from recognition import ITEMS, ROOT, identify_icon
        from tools.ocr_benchmark import counter
        with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
            icon = data['images'][data['ids'].tolist().index('q2wk')]
        tile = Image.new('RGB',(74,76),(34,32,31))
        tile.paste(Image.fromarray(icon).resize((61,47)),(7,18))
        counter(tile,12,False)
        a,b = ITEMS['q2wk'],ITEMS['7lpwr']
        # Inject only the close fixed-scale scores. Refit the real sprites.
        for aligned,expected in [({a:.98,b:.97},a),({a:.98,b:.98},''),
                                 ({b:.98,a:.97},''),({a:.98,b:.97,'absent':.96},'')]:
            with self.subTest(aligned=aligned):
                self.assertEqual(identify_icon(np.asarray(tile),aligned=aligned)[0],expected)

    def test_local_pixels_need_visible_detail(self):
        from recognition import distinct_pixels
        target = np.full((128,3),100,np.float32)
        rival = target.copy()
        self.assertFalse(distinct_pixels(target,target,rival))
        rival[:8] = 180
        self.assertFalse(distinct_pixels(target,target,rival))
        rival[:48] = 180
        self.assertTrue(distinct_pixels(target,target,rival))
        self.assertFalse(distinct_pixels(rival,target,rival))

    def test_inventory_fit_confirms_close_rigid_winner(self):
        from PIL import Image
        from recognition import ITEMS, ROOT, identify_icon
        from tools.ocr_benchmark import counter
        with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
            ids,icons = data['ids'].tolist(),data['images']
        for key,width,size in [('q2wk',74,(61,47)),('4q31n',148,(116,72))]:
            tile = Image.new('RGB',(width,76),(34,32,31))
            icon = Image.fromarray(icons[ids.index(key)]).resize(size)
            tile.paste(icon,((width-size[0])//2,(76-size[1])//2))
            counter(tile,12,False)
            with self.subTest(key=key):
                self.assertEqual(identify_icon(np.asarray(tile))[0],ITEMS[key])

    def test_inventory_close_winner_needs_unique_support(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76,74,3),np.uint8)
        for labels,projected in [(['A','A'],{'A':.99}), (['A'],{'A':.99,'B':.97}),
                                 (['A'],{'B':.99})]:
            def flexible(tile, mail, *, proof):
                proof.update(projected)
                return {'A':.995,'B':.8},True
            with patch('recognition.icon_scores',return_value={}), \
                    patch('recognition.icon_index',return_value=(labels,None,None)), \
                    patch('recognition.aspect_check',side_effect=flexible), \
                    patch('recognition.central_icon_scores',return_value={}):
                name,_ = identify_icon(tile,aligned={'A':.955,'B':.95})
                self.assertFalse(name)

    def test_reduced_mail_edges_with_unequal_scales(self):
        from PIL import Image
        from recognition import ITEMS, ROOT, identify_icon
        from tools.ocr_benchmark import counter
        with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
            ids,icons = data['ids'].tolist(),data['images']
        for key,size in [('ext_wCo7E5shn',(40,32)),('ext_wI4LigL7H',(32,42))]:
            tile = Image.new('RGB',(74,76),(34,32,31))
            icon = Image.fromarray(icons[ids.index(key)]).resize(size)
            tile.paste(icon,((74-size[0])//2,(76-size[1])//2))
            counter(tile,12,True)
            with self.subTest(key=key):
                self.assertEqual(identify_icon(np.asarray(tile),mail=True)[0],ITEMS[key])

    def test_amount_on_item_is_not_stack_size(self):
        from unittest.mock import patch
        from recognition import denomination_choices, denomination_index
        labels = ['20 жетонов','500 жетонов','50 жетонов','20 кредитов','Модель 20']
        art = np.full((5,32,32,3),33,np.uint8)
        art[:,8:24,4:28] = (90,140,160)
        art[1,15,15] = (130,150,190)
        art[2] = 255-art[2]
        for fn in (denomination_choices,denomination_index):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)
        with patch('recognition.icon_index',return_value=(labels,art,None)):
            self.assertEqual(denomination_choices(labels[0]),tuple(labels[:2]))
            for label in labels[2:]:
                self.assertFalse(denomination_choices(label))

    def test_reverse_projection_requires_independent_support(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76, 74, 3), np.uint8)
        for projected in ({'B':.99, 'C':.98}, {'C':.99}, {'B':.99, 'C':.87}):
            def flexible(tile, mail, *, proof):
                proof.update(projected)
                return {'B':.99, 'C':.85}, True
            with patch('recognition.icon_scores', return_value={'A':.83}), \
                    patch('recognition.registered_icons', return_value={'A':.91}), \
                    patch('recognition.aspect_check', side_effect=flexible), \
                    patch('recognition.central_icon_scores', return_value={}):
                name, options = identify_icon(tile)
                if projected.get('C')==.87:
                    self.assertEqual(name, 'B')
                else:
                    self.assertFalse(name)
                    self.assertIn('B', options)

    def test_independent_fit_can_expose_a_missing_neighbour(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76, 74, 3), np.uint8)
        with patch('recognition.icon_scores', return_value={'A':.87}), \
                patch('recognition.registered_icons', return_value={'A':.98}), \
                patch('recognition.aspect_check', return_value=({'A':.99,'B':.989},True)):
            self.assertEqual(identify_icon(tile, mail=True), ('', ('A','B')))

    def test_name_and_quantity_use_the_same_rectangle(self):
        from unittest.mock import patch
        from PIL import Image
        from recognition import scan
        im = np.full((76,148,3),32,np.uint8)
        im[:,74:] = 52
        log = []
        def identify(tile,*args,**kwargs):
            key = int(tile[0,0,0])
            log.append(('item',key))
            return ('Медь' if key==32 else 'Латунь'), ()
        def quantity(tile,*args):
            key = int(tile[0,0,0])
            log.append(('qty',key))
            return (27 if key==32 else 47), False
        boxes = [(0,0,74,76),(74,0,74,76)]
        with patch('recognition.grid_boxes',return_value=boxes), \
                patch('recognition.occupied',return_value=True), \
                patch('recognition.identify_icon',side_effect=identify), \
                patch('recognition.inventory_quantity',side_effect=quantity):
            stacks = scan(Image.fromarray(im),{},[],grid=True)
        self.assertEqual(log,[('item',32),('qty',32),('item',52),('qty',52)])
        self.assertEqual([(s.name,s.qty) for s in stacks],[('Медь',27),('Латунь',47)])

    def test_mixed_row_faded_ends_need_content_and_both_locks(self):
        from recognition import mixed_card_row
        gray = np.full((144,504),35,np.uint8)
        for i,bottom in enumerate((130,68,68,130)):
            left = 12 + 120*i
            gray[bottom-1,left+4:left+117] = 130
            gray[23:52,left+28:left+85] = 105
        # A faint continuation over a slightly lighter background is
        # visible but no longer survives the strong horizontal opening.
        gray[63:70,256:271] = 46
        gray[67,256:271] = 60
        for x in (162,222,282,342):
            self.assertIsNone(mixed_card_row(gray))
            gray[92:98,x-4:x+4] = 95
            gray[98:107,x-6:x+6] = 110
        boxes,_ = mixed_card_row(gray)
        self.assertEqual(boxes,[(12,7,120,123),(132,7,120,61),
                                (252,7,120,61),(372,7,120,123)])
        for left in (12,132,252,372):
            empty = gray.copy()
            empty[23:52,left+28:left+85] = 35
            self.assertIsNone(mixed_card_row(empty))
        gray[67,256:271] = 46
        self.assertIsNone(mixed_card_row(gray))

    def test_mixed_row_requires_locks_under_every_short_card(self):
        from recognition import mixed_card_row
        gray = np.full((144, 504), 35, np.uint8)
        for i, bottom in enumerate([130, 68, 68, 130]):
            left = 12 + 120 * i
            gray[bottom-1, left+4:left+117] = 130
        for x in [162, 222, 282, 342]:
            self.assertIsNone(mixed_card_row(gray))
            gray[92:98, x-4:x+4] = 95
            gray[98:107, x-6:x+6] = 110
        boxes, _ = mixed_card_row(gray)
        self.assertEqual(boxes, [(12, 7, 120, 123), (132, 7, 120, 61),
                                 (252, 7, 120, 61), (372, 7, 120, 123)])

    def test_mail_bow_needs_matching_shape_and_colour(self):
        from recognition import short_gift_set
        im = np.full((76, 148, 3), 35, np.uint8)
        for x in (0, 74):
            im[32:47, x+18:x+56] = (40, 85, 100)
        hints = {(x, 0, 74, 76): 'Обычный подарок' for x in (0, 74)}
        self.assertFalse(short_gift_set(im, hints))
        im[27:31, 34:40] = (145, 105, 55)
        self.assertTrue(short_gift_set(im, hints))
        im[32:47, 92:130] = (90, 60, 35)
        self.assertFalse(short_gift_set(im, hints))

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

    def test_short_cards_above_locked_row_beside_tall_items(self):
        from PIL import Image
        from recognition import cropped_grid, cv
        from tools.ocr_benchmark import counter
        # Full-height dividers suggest square cards. The two on the
        # right have a bottom rule halfway down and padlocks beneath them.
        im = np.full((152,888,3),33,np.uint8)
        expected = []
        for j in range(6):
            x,h = j*148,152 if j<4 else 76
            im[24:h-15,x+31:x+117] = (80,120,150)
            im[h-1,x+4:x+144] = 190
            top = Image.fromarray(im[:76,x:x+148])
            counter(top,17,False)
            im[:76,x:x+148] = np.asarray(top)
            if h==76:
                yy,xx = np.indices((76,148))
                im[76:,x:x+148] = np.where((xx+yy)%8<2,34,44)[:,:,None]
                for off in (37,111):
                    im[108:121,x+off-6:x+off+6] = 95
            im[:,x] = 0
            expected.append((x,0,148,h))
        for left in (0,296):
            with self.subTest(left=left):
                pic = im[:,left:]
                boxes,unit = cropped_grid(pic,cv.cvtColor(pic,cv.COLOR_RGB2GRAY))
                target = [(x-left,y,w,h) for x,y,w,h in expected if x>=left]
                self.assertEqual(boxes,target)
                self.assertEqual(unit,76)

    def test_cropped_edge_does_not_move_internal_strokes(self):
        from recognition import column_fits
        # Missing rules inside the 2-slot cards. The last cell has lost
        # five pixels to the selection boundary. Test the mirror too.
        width = 611
        visible = [24,172,246,320,542]
        expected = [24,98,172,246,320,394,468,542,611]
        for mirror in (False,True):
            xs = [width-x for x in reversed(visible)] if mirror else visible
            wanted = [width-x for x in reversed(expected)] if mirror else expected
            strength = np.zeros(width)
            strength[xs] = .98
            matches = list(column_fits(strength,xs,266,True))
            self.assertIn((wanted,74,76),[fit[:3] for fit in matches])

    def test_faint_rule_requires_locked_space_below(self):
        from recognition import above_locks, cv
        box = (0,0,100,102)
        tile = np.full((102,100,3),34,np.uint8)
        tile[50,4:-4] = 65
        def upper():
            return above_locks(tile,cv.cvtColor(tile,cv.COLOR_RGB2GRAY),box,box)
        self.assertEqual(upper(),box)
        yy,xx = np.indices((51,100))
        tile[51:] = np.where((xx+yy)%8<2,34,44)[:,:,None]
        self.assertEqual(upper(),(0,0,100,51))
        # A dark item with a counter next to a padlock must not be lost.
        tile[55:64,33:45] = 214
        tile[66:91,10:40] = (54,40,20)
        self.assertEqual(upper(),box)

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

    def test_off_center_icons_and_conflicts(self):
        from PIL import Image
        from recognition import icon_index, identify_icon
        from unittest.mock import patch
        names,icons,_ = icon_index()
        for name in ('Латунь','Охотничья пуля 12 калибра'):
            for size in (43,50,62):
                with self.subTest(name=name,size=size):
                    tile = Image.new('RGB',(74,76),(33,33,33))
                    art = Image.fromarray(icons[names.index(name)]).resize((size,size))
                    tile.paste(art,((74-size)//2+3,(76-size)//2-2))
                    self.assertEqual(identify_icon(np.asarray(tile),mail=size<55)[0],name)
        with patch('recognition.icon_scores',return_value={'A':.98}), \
                patch('recognition.registered_icons',return_value={'B':.99}):
            name,choices = identify_icon(np.asarray(tile))
            self.assertFalse(name)
            self.assertEqual(set(choices),{'A','B'})

    def test_shifted_sample_and_ambiguous_labels(self):
        from recognition import similar, signature, cv
        source = np.full((76,74,3),33,np.uint8)
        cv.circle(source,(32,37),14,(165,83,24),-1)
        cv.rectangle(source,(21,31),(49,39),(23,121,165),-1)
        shifted = cv.warpAffine(source,np.float32([[1,0,4],[0,1,-3]]),(74,76))
        samples = [('A',74/76,signature(source),source)]
        self.assertEqual(similar(shifted,samples),'A')
        samples.append(('B',74/76,signature(source),source))
        self.assertIsNone(similar(shifted,samples))

    def test_inventory_selection_with_partial_dividers(self):
        from PIL import Image
        from recognition import cv, inventory_panels, reading_order

        # Rows can contain a mix of 1x1, 2x1, and 2x2 cards. The final
        # tall card of the sparse grid extends below the selection.
        layouts = [
            (7,3,[(0,0,2,2),(2,0,1,1),(3,0,2,1),(5,0,2,1),(2,1,2,2)]),
            (8,3.55,[(0,0,2,2),(5,0,2,1),(4,1,2,1),(4,2,2,2)]),
            (6,2,[(0,0,2,2),(2,0,2,1),(4,0,2,2),(2,1,2,1)]),
            (6,1,[(0,0,2,1),(2,0,2,1),(4,0,2,1)]),
        ]
        for cols,rows,items in layouts:
            a = np.full((76*4+16,74*cols+16,3),48,np.uint8)
            for x in range(8,74*cols+9,74):
                a[8:,x] = 0
            for y in range(8,len(a),76):
                a[y,8:-7] = 0
            expected = []
            for col,row,cells,lines in items:
                x,y,w,h = 8+col*74,8+row*76,cells*74,lines*76
                a[y+1:y+h,x+1:x+w] = 33
                a[y+20:y+h-12,x+16:x+w-16] = (120,85,58)
                a[y+7:y+16,x+w-23:x+w-5] = 206
                a[y+h-1,x+4:x+w-4] = 178
                if lines==2:
                    a[y+23,x+7:x+w-7] = 132
                expected.append((x,y,w,min(h,round(76*rows)+8-y)))
            for trim in (0,9):
                bottom = round(76*rows)+16-trim if rows%1==0 else round(76*rows)+8
                pic = Image.fromarray(a[trim:bottom,trim:len(a[0])-trim])
                for scale in (.75,1,1.5):
                    with self.subTest(rows=rows,trim=trim,scale=scale):
                        im = np.asarray(pic.resize(tuple(round(x*scale) for x in pic.size)))
                        panels = inventory_panels(im,cv.cvtColor(im,cv.COLOR_RGB2GRAY))
                        found = reading_order([b for panel,_ in panels for b in panel])
                        target = (np.array(expected)-[trim,trim,0,0])*scale
                        np.testing.assert_allclose(found,target,atol=4)

    def test_two_wide_stacks_beside_tall_cards(self):
        from PIL import Image
        from recognition import cv, inventory_panels, reading_order
        a = np.full((188,612,3),50,np.uint8)
        expected = [(11,8,148,152),(159,8,148,152),(307,8,148,152),
                    (455,8,148,76),(455,84,148,76)]
        for x,y,w,h in expected:
            a[y:y+h,x:x+w] = 33
            a[y:,x] = a[y:,x+w] = 0
            a[y,x:x+w] = 0
            a[y+h-1,x+4:x+w-4] = 187
            a[y+6:y+16,x+w-23:x+w-5] = 220
            a[y+h//4:y+3*h//4,x+30:x+w-30] = (122,85,58)
            if h>76:
                a[y+23,x+6:x+w-8] = 153
        for scale in (.67,.8,1,1.25,1.5,2):
            with self.subTest(scale=scale):
                pic = Image.fromarray(a).resize(tuple(round(k*scale) for k in a.shape[1::-1]))
                im = np.asarray(pic)
                panels = list(inventory_panels(im,cv.cvtColor(im,cv.COLOR_RGB2GRAY)))
                found = reading_order([b for panel,_ in panels for b in panel])
                np.testing.assert_allclose(found,np.array(expected)*scale,atol=3)
                self.assertAlmostEqual(panels[0][1],76*scale,delta=2)

    def test_large_titled_strip_with_cropped_borders(self):
        from PIL import Image, ImageDraw
        from recognition import cv, inventory_panels, reading_order
        from tools.ocr_benchmark import counter
        image = Image.new('RGB',(460,168),'#303030')
        expected = []
        for j in range(3):
            tile = Image.new('RGB',(148,152),'#22201f')
            draw = ImageDraw.Draw(tile)
            draw.line((0,0,0,151),'black')
            draw.line((0,0,147,0),'black')
            draw.rectangle((22,42,122,136),fill='#806048')
            draw.line((7,23,141,23),'#999999')
            draw.line((4,151,144,151),'#bbbbbb')
            counter(tile,12,False)
            image.paste(tile,(8+148*j,8))
            expected.append((8+148*j,8,148,152))
        for trim,scale in ((4,1.5),(9,2)):
            with self.subTest(trim=trim,scale=scale):
                pic = image.crop((trim,trim,image.width-trim,image.height-trim))
                im = np.asarray(pic.resize(tuple(round(n*scale) for n in pic.size)))
                panels = inventory_panels(im,cv.cvtColor(im,cv.COLOR_RGB2GRAY))
                boxes = reading_order([b for panel,_ in panels for b in panel])
                np.testing.assert_allclose(boxes,(np.array(expected)-[trim,trim,0,0])*scale,atol=4)

    def test_title_with_pale_artwork_or_second_counter(self):
        from PIL import Image
        from recognition import split_wide_cards
        from tools.ocr_benchmark import counter
        im = np.full((152,148,3),33,np.uint8)
        im[23,7:-7] = 153
        im[75,4:-4] = 192
        im[25:65,30:110] = (130,85,60)
        im[105:138,22:120] = (120,98,78)
        im[83:94,104:116] = 205
        box = (0,0,148,152)
        self.assertEqual(split_wide_cards(im,box),[box])
        im[83:94,104:116] = 33
        bottom = Image.fromarray(im[76:])
        counter(bottom,12,False)
        im[76:] = np.asarray(bottom)
        self.assertEqual(split_wide_cards(im,box),[(0,0,148,76),(0,76,148,76)])

    def test_catalogue_proportions_and_aliases(self):
        from PIL import Image
        from recognition import icon_index, identify_icon
        names,icons,_ = icon_index()
        for name,size in [('Баллон с пропаном',(23,46)),('Ящик кустарных гранат',(46,23)),
                          ('Штурмовой ПНВ',(46,46))]:
            tile = Image.new('RGB',(74,76),'#222121')
            art = Image.fromarray(icons[names.index(name)]).resize(size)
            tile.paste(art,((74-art.width)//2,(76-art.height)//2))
            for scale in (.67,.8,1,1.5,2):
                with self.subTest(name=name,scale=scale):
                    im = tile.resize(tuple(round(k*scale) for k in tile.size))
                    answer,choices = identify_icon(np.asarray(im),mail=True)
                    if name=='Штурмовой ПНВ':
                        self.assertFalse(answer)
                        self.assertTrue({name,'ПНВ О1М','Сломанный ПНВ'} <= set(choices))
                        self.assertGreater(len(choices),5)
                    else:
                        self.assertEqual(answer,name)

    def test_stretched_icons(self):
        from PIL import Image
        from recognition import icon_index, identify_icon
        names,icons,_ = icon_index()
        for name,w,h,mail in [('Успокоительное Профессора',50,65,False),
                              ('Латунь',65,50,False),('Военная аптечка',32,43,True),
                              ('Краска «Льдины»',43,32,True)]:
            with self.subTest(name=name):
                image = Image.new('RGB',(74,76),(33,33,33))
                art = Image.fromarray(icons[names.index(name)]).resize((w,h))
                image.paste(art,((74-w)//2+2,(76-h)//2-1))
                self.assertEqual(identify_icon(np.asarray(image),mail=mail),(name,()))

    def test_fit_preserves_near_ties_and_rejects_disagreement(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76,74,3),np.uint8)
        # A high score after fitting both axes cannot break a tie. Neither
        # can it outweigh disagreement between colour and edge evidence.
        for aligned,extra,agrees in [({'A':.998,'B':.9975},{'A':.996},True),
                                     ({'A':.95,'B':.94},{'A':.995},True),
                                     ({'A':.95,'B':.89},{'B':.995},True),
                                     ({'A':.95,'B':.89},{'A':.995},False)]:
            with self.subTest(aligned=aligned,extra=extra,agrees=agrees), \
                    patch('recognition.icon_scores',return_value={}), \
                    patch('recognition.registered_icons',return_value=aligned), \
                    patch('recognition.aspect_check',return_value=(extra,agrees)), \
                    patch('recognition.central_icon_scores',return_value={}):
                name,options = identify_icon(tile)
                self.assertFalse(name)
                self.assertEqual(set(options),{'A','B'})

    def test_artwork_rounding_alone_cannot_pick_a_name(self):
        from unittest.mock import patch
        from recognition import pooled_icon_vectors, ranked_icons, rounded_aliases
        icons = np.full((3,32,32,3),33,np.uint8)
        icons[:,8:20,10:21] = (164,82,25)
        icons[1,13,14,2] += 1
        icons[2,13,14,2] += 12
        index = pooled_icon_vectors(icons[:,8:24,4:28])
        rounded_aliases.cache_clear()
        self.addCleanup(rounded_aliases.cache_clear)
        with patch('recognition.artwork_groups',return_value=(np.arange(3),[['A'],['B'],['C']])), \
                patch('recognition.pooled_icon_index',return_value=index), \
                patch('recognition.icon_index',return_value=([],icons,None)):
            # The shortlist missed B. It must still tie A, even if the
            # dissimilar C was returned as the runner-up.
            scores = ranked_icons([0,2],np.array([.999,.8]))
            self.assertEqual(scores,{'A':.999,'B':.999,'C':.8})

    def test_aspect_fit_only_on_unanswered_cards(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76,74,3),np.uint8)
        with patch('recognition.icon_scores',return_value={}), \
                patch('recognition.registered_icons',return_value={'A':.98,'B':.89}), \
                patch('recognition.aspect_check',side_effect=AssertionError('unnecessary retry')):
            self.assertEqual(identify_icon(tile),('A',()))

    def test_reduced_inventory_fit_only_suggests(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((51, 99, 3), np.uint8)
        with patch('recognition.icon_scores', return_value={}), \
                patch('recognition.registered_icons', return_value={'A':.93, 'B':.86}), \
                patch('recognition.aspect_check', return_value=({'A':.99}, True)), \
                patch('recognition.central_icon_scores', return_value={}):
            self.assertEqual(identify_icon(tile), ('', ('A', 'B')))

    def test_aspect_options_preserve_order_for_crop_retry(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76,74,3),np.uint8)
        with patch('recognition.icon_scores',return_value={}), \
                patch('recognition.registered_icons',return_value={'A':.91,'B':.90}), \
                patch('recognition.aspect_check',return_value=({'C':.998,'A':.96},False)), \
                patch('recognition.central_icon_scores',return_value={}):
            self.assertEqual(identify_icon(tile,mail=True),('',('A','B','C')))

    def test_extra_suggestions_cannot_set_a_price(self):
        from unittest.mock import patch
        from recognition import identify_icon
        tile = np.zeros((76,74,3),np.uint8)
        # A cropped central patch may look certain despite ambiguous artwork.
        with patch('recognition.icon_scores',return_value={}), \
                patch('recognition.registered_icons',return_value={'A':.88,'B':.877}), \
                patch('recognition.central_icon_scores',return_value={'C':.999}):
            name,choices = identify_icon(tile)
            self.assertFalse(name)
            self.assertEqual(set(choices),{'A','B','C'})

if __name__ == '__main__':
    unittest.main()
