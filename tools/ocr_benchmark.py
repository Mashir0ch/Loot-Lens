"""Reproducible synthetic OCR checks. No prices, saved samples or network access."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import recognition as rec

SCALES = (.67, .8, 1, 1.125, 1.25, 1.5, 1.75, 2)
QUANTITIES = (1, 2, 5, 6, 11, 12, 16, 41, 56, 65, 80, 119, 228, 405)
BACKGROUND = (34, 32, 31)
# Fixed UI-like glyphs at 100% scale. Do not import the production templates.
# Includes the thin 1 and lower-left gap of 5 from the counter regressions.
DIGITS = {
    '0': [(1,0),(6,0),(7,1),(7,9),(6,10),(1,10),(0,9),(0,1),(1,0)],
    '1': [(1,3),(4,0),(4,10)],
    '2': [(0,1),(1,0),(6,0),(7,1),(7,3),(1,6),(0,7),(0,10),(7,10)],
    '3': [(0,0),(6,0),(7,1),(7,4),(6,5),(2,5),(6,5),(7,6),(7,9),(6,10),(0,10)],
    '4': [(6,10),(6,0),(0,7),(7,7)],
    '5': [(7,0),(0,0),(0,5),(6,5),(7,6),(7,9),(6,10),(1,10),(0,9)],
    '6': [(7,1),(6,0),(1,0),(0,1),(0,9),(1,10),(6,10),(7,9),(7,6),(6,5),(0,5)],
    '7': [(0,0),(7,0),(2,10)],
    '8': [(1,5),(0,4),(0,1),(1,0),(6,0),(7,1),(7,4),(6,5),(1,5),(0,6),
          (0,9),(1,10),(6,10),(7,9),(7,6),(6,5)],
    '9': [(0,9),(1,10),(6,10),(7,9),(7,1),(6,0),(1,0),(0,1),(0,4),(1,5),(7,5)],
}


def counter(image, quantity, mail):
    pen = ImageDraw.Draw(image)
    text = str(quantity)
    x = 58-9*len(text) if mail else image.width-10
    y, width = (60, 6) if mail else (9, 5)
    pen.line((x,y,x+width,y+width+1), 'white')
    pen.line((x+width,y,x,y+width+1), 'white')
    for j,c in enumerate(text):
        left = x+8+9*j if mail else x-1-8*(len(text)-j)
        points = [(left+u,57+v) if mail else (left+round(u*6/7),7+round(v*.8))
                  for u,v in DIGITS[c]]
        pen.line(points, '#eeeeee')


def digest(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'big')


def family_roots(ids, names, icons):
    """Keep transitive name, ID and pixel duplicates together across all scenes."""
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, (key, name, icon) in enumerate(zip(ids, names, icons)):
        for field in (('id', key), ('name', rec.norm(name)), ('image', icon.tobytes())):
            j = first.setdefault(field, i)
            a, b = find(i), find(j)
            parent[max(a,b)] = min(a,b)
    return [find(i) for i in range(len(names))]


def family_ids(ids, names, icons):
    """Canonical ID independent of input ordering, even for indirect links."""
    roots = family_roots(ids, names, icons)
    labels = {}
    for root,key in zip(roots,ids):
        labels[root] = min(labels.get(root,key),key)
    return [labels[root] for root in roots]


def partitions(ids, names, icons):
    # Keep the historical split based on the first member in catalogue order.
    return ['holdout' if digest('split-v1/' + ids[root]) % 4 == 0 else 'dev'
            for root in family_roots(ids,names,icons)]


def reserve_families(order, families, used, limit=None):
    selected = []
    for i in order:
        if families[i] not in used:
            used.add(families[i])
            selected.append(i)
            if len(selected)==limit:
                break
    return selected


def originals(roots, icons):
    """Use only PNGs that reproduce a shipped thumbnail byte for byte."""
    keys = {icon.tobytes() for icon in icons}
    paths = {}
    for root in roots:
        for folder in ('ru/icons', 'global/icons'):
            directory = root / folder
            if not directory.is_dir():
                raise ValueError(f'No icon directory at {directory}')
            for path in sorted(directory.rglob('*.png')):
                with Image.open(path) as image:
                    rgba = image.convert('RGBA')
                base = Image.new('RGB', rgba.size, BACKGROUND)
                base.paste(rgba, mask=rgba.getchannel('A'))
                key = base.resize((32,32), Image.Resampling.BICUBIC).tobytes()
                if key in keys:
                    paths.setdefault(key, path)
    return {i:paths[icon.tobytes()] for i,icon in enumerate(icons)
            if icon.tobytes() in paths}


class Catalogue:
    def __init__(self, roots):
        self.names, self.icons, _ = rec.icon_index()
        with np.load(ROOT / 'icons.npz', allow_pickle=False) as data:
            self.ids = data['ids'].tolist()
        self.split = partitions(self.ids, self.names, self.icons)
        self.files = originals(roots, self.icons)
        self.aliases = rec.artwork_groups()[1]

    def artwork(self, i):
        if i in self.files:
            with Image.open(self.files[i]) as image:
                return image.convert('RGBA')
        return Image.fromarray(self.icons[i]).convert('RGBA')


def card(data, i, mail, stress=False):
    """Draw artwork first and the UI on top. Never derive labels from a prediction."""
    rng = random.Random(digest(f'card-v1/{i}/{mail}/{stress}'))
    art = data.artwork(i)
    aspect = art.width / art.height
    cols, rows = 1 + (aspect > 1.5), 1 + (aspect < .67)
    w, h = (74, 76) if mail else (74*cols, 76*rows)
    scale = rng.choice(SCALES)
    size = rng.uniform(.52, .68) if mail else rng.uniform(.79, 1.01)
    stretch = rng.choice((.75, .83, 1.18, 1.33)) if stress else rng.uniform(.955,1.045)
    aw, ah = (74*cols/max(cols,rows), 76*rows/max(cols,rows)) if mail else (w,h)
    width = round(aw*size*min(1,stretch))
    height = round(ah*size/max(1,stretch))
    shift = 5 if stress else 3
    x = (w-width)//2 + rng.randint(-shift,shift)
    y = (h-height)//2 + rng.randint(-shift,shift)
    brightness = rng.uniform(.64 if stress else .77,1.15)
    bg = rng.randrange(26,42)
    base = Image.new('RGB', (w,h), (bg+1,bg,bg-1))
    sprite = art.resize((width,height), rng.choice((Image.Resampling.BICUBIC,
                                                     Image.Resampling.BILINEAR)))
    base.paste(sprite,(x,y),sprite.getchannel('A'))
    gain = brightness * np.array([rng.uniform(.97,1.03) for _ in range(3)])
    pixels = (np.asarray(base).astype(float)-33)*gain+33
    base = Image.fromarray(pixels.round().clip(0,255).astype('uint8'))
    quantity = rng.choice(QUANTITIES)
    counter(base, quantity, mail)
    if stress:
        # Keep the counter visible but remove a varying part of the border.
        edge = rng.randrange(2,6)
        base = base.crop((edge,0,w,h-edge//2))
    tile = base.resize(tuple(round(d*scale) for d in base.size))
    return np.asarray(tile), dict(dpi=scale, stretch=round(stretch,3), qty=quantity)


def icons(data, indices, stress=False):
    for i in indices:
        for mail in (False, True):
            tile, params = card(data, i, mail, stress)
            start = time.perf_counter()
            answer, options = rec.identify_icon(tile, mail=mail)
            ms = (time.perf_counter()-start)*1000
            name = data.names[i]
            outcome = ('auto' if answer == name else 'wrong' if answer else
                       'choice' if name in options else 'miss')
            yield dict(i=i, split=data.split[i], view='mail' if mail else 'inventory',
                       png=i in data.files, shared=len(data.aliases[i])>1,
                       outcome=outcome, answer=answer, options=options,
                       ms=round(ms,3), **params)


def overlay(data, indices):
    """Measure counters on exactly the same artwork as the ordinary icon suite."""
    with rec.ocr_engines() as (_, digits):
        digits.SetVariable('tessedit_char_whitelist','0123456789xX')
        for i in indices:
            for mail in (False,True):
                tile, params = card(data,i,mail)
                h,w = tile.shape[:2]
                unit = h/(2 if h>1.5*w else 1)
                start = time.perf_counter()
                qty = (rec.mail_count(tile,digits) if mail else
                       rec.inventory_quantity(tile,digits,unit,True)[0])
                ms = (time.perf_counter()-start)*1000
                yield dict(i=i, split=data.split[i], view='mail' if mail else 'inventory',
                           expected=params['qty'], answer=qty, dpi=params['dpi'],
                           outcome='correct' if params['qty']==qty else 'wrong' if qty else 'miss',
                           ms=round(ms,3))


def resampled_cards(data, indices, limit):
    """Random multi-digit counters with fractional crop offsets and different filters."""
    split = data.split[indices[0]]
    rng = random.Random(87892234 if split=='dev' else 98761234)
    probes = (2,5,6,8,12,16,18,21,51,55,56,60,65,66,68,75,80,85,88,110,119,
              180,228,405,560,888,1024)
    scales = (.66,.67,.69,.72,.75,.8,.84,.875,1,1.125,1.375,1.5,1.75,2)
    filters = (Image.Resampling.BICUBIC,Image.Resampling.BICUBIC,
               Image.Resampling.BILINEAR,Image.Resampling.LANCZOS)
    for serial in range(limit):
        i = rng.choice(indices)
        art = data.artwork(i)
        q = rng.choice(probes) if serial%2==0 else rng.randint(1,9999 if serial%7==0 else 999)
        scale = rng.choice(scales)
        bg = rng.randint(24,56)
        method = rng.choice(filters)
        pad = rng.randint(0,10)
        for mail in (False,True):
            tile = Image.new('RGB',(74,76),(bg+1,bg,bg-1))
            size = rng.randint(38,56) if mail else rng.randint(60,79)
            sprite = art.resize((size,size))
            pos = ((74-size)//2+rng.randint(-3,3),(76-size)//2+rng.randint(-3,3))
            tile.paste(sprite,pos,sprite.getchannel('A'))
            counter(tile,q,mail)
            # The UI is scaled before the user selects a card. Even with
            # identical pitch this changes the subpixel phase of the text.
            canvas = Image.new('RGB',(74+2*pad,76+2*pad),(22,22,22))
            canvas.paste(tile,(pad,pad))
            scaled = canvas.resize(tuple(round(s*scale) for s in canvas.size),method)
            edge = round(pad*scale)
            crop = scaled.crop((edge,edge,scaled.width-edge,scaled.height-edge))
            yield np.asarray(crop),dict(i=i,split=split,serial=serial,expected=q,dpi=scale,
                                        pad=pad,resample=method.name,view='mail' if mail else 'inventory')


def resampled(data, indices, limit):
    with rec.ocr_engines() as (_,digits):
        digits.SetVariable('tessedit_char_whitelist','0123456789xX')
        for tile,meta in resampled_cards(data,indices,limit):
            start = time.perf_counter()
            qty = (rec.mail_count(tile,digits) if meta['view']=='mail' else
                   rec.inventory_quantity(tile,digits,len(tile),True)[0])
            ms = (time.perf_counter()-start)*1000
            yield dict(**meta,answer=qty,ms=round(ms,3),
                       outcome='correct' if qty==meta['expected'] else 'wrong' if qty else 'miss')


def scene(data, ids, view, serial, font=None, *, stretched=False):
    """One labelled screenshot. Its DPI and crop variants stay in the same split."""
    rng = random.Random(digest(f'scene-v1/{serial}/{view}'))
    distortion = random.Random(digest(f'proportions-v1/{serial}/{view}')) if stretched else None
    mail = view == 'mail'
    if mail:
        layout = [(i,0,1,1) for i in range(5)] + [(0,1,1,1)]
        image = Image.new('RGB',(410,172),'#111010')
    else:
        layout = ([(0,0,2,2),(2,0,2,2),(4,0,2,2)] if view == 'titles' else
                  [(0,0,1,1),(1,0,1,1),(2,0,2,1),(4,0,1,2),
                   (0,1,1,1),(1,1,1,1),(2,1,2,1)])
        cols = max(x+w for x,y,w,h in layout)
        image = Image.new('RGB',(cols*74+16,168),'#303030')
        pen = ImageDraw.Draw(image)
        for x in range(8, image.width-7, 74):
            pen.line((x,8,x,160),'black')
        for y in range(8,161,76):
            pen.line((8,y,image.width-8,y),'black')
    expected = []
    for j,(col,row,cols,rows) in enumerate(layout):
        i = ids[j]
        name = data.names[i]
        quantity = QUANTITIES[(serial*5+j) % len(QUANTITIES)]
        if stretched:
            quantity = (27,47,65,80,12,2,5,6,34,115)[(serial*3+j)%10]
        x,y = 8+col*(79 if mail else 74), 8+row*(81 if mail else 76)
        w,h = cols*74, rows*76
        tile = Image.new('RGB',(w,h),BACKGROUND)
        art = data.artwork(i)
        size = rng.uniform(.53,.61) if mail else rng.uniform(.82,.98)
        aw,ah = round(w*size), round(h*size)
        if mail and art.width > 1.5*art.height:
            ah //= 2
        if mail and art.height > 1.5*art.width:
            aw //= 2
        dx,dy = rng.randint(-2,2),0
        if stretched:
            ratio = distortion.choice((.75,.83,1.18,1.33))
            aw,ah = round(aw*min(1,ratio)),round(ah/max(1,ratio))
            dx,dy = distortion.randint(-4,4),distortion.randint(-4,4)
        sprite = art.resize((aw,ah))
        tile.paste(sprite, ((w-aw)//2+dx, (h-ah)//2+dy), sprite.getchannel('A'))
        if stretched:
            brightness = distortion.uniform(.72,1.15)
            rgb = (np.asarray(tile,dtype=float)-33)*brightness+33
            tile = Image.fromarray(rgb.round().clip(0,255).astype('uint8'))
        if not mail:
            draw = ImageDraw.Draw(tile)
            draw.line((0,0,0,h-1),'black')
            draw.line((0,0,w-1,0),'black')
            draw.line((4,h-1,w-4,h-1),'#bbbbbb')
            if view == 'titles':
                draw.line((7,23,w-7,23),'#999999')
                draw.text((6,6),'Класс A',font=font,fill='#aaaaaa')
                draw.text((6,26),name,font=font,fill='white',stroke_width=1,stroke_fill='#181818')
                draw.text((6,h-19),'1.25 кг',font=font,fill='#aaaaaa')
        counter(tile,quantity,mail)
        image.paste(tile,(x,y))
        expected.append((i,name,quantity,(x,y,w,h)))
    return image,expected


def overlap(a,b):
    x,y,w,h = a
    l,t,u,v = b
    area = max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return area / (w*h+u*v-area)


def score_scan(stacks, expected):
    # At IoU >= .8 no box can cover two disjoint expected cards. Match by
    # position, not output index: one missing card must not shift all labels.
    remaining = set(range(len(stacks)))
    fields = []
    for i,name,qty,box in expected:
        iou, j = max(((overlap(box,stacks[k].box),k) for k in remaining), default=(0,None))
        if iou < .8:
            fields.append(dict(i=i,found=False,expected=qty))
            continue
        remaining.remove(j)
        stack = stacks[j]
        fields.append(dict(i=i,found=True,position=j,expected=qty,qty=stack.qty,answer=stack.name,
                           source=stack.source,correct=stack.name==name,
                           choice=name in stack.candidates,options=len(stack.candidates),
                           top5=name in stack.candidates[:5]))
    return fields, [stacks[j] for j in sorted(remaining)]


def scan_variant(data, image, expected, view, serial, scale, trim):
    pic = image.crop((trim,trim,image.width-trim,image.height-trim))
    pic = pic.resize(tuple(round(d*scale) for d in pic.size))
    boxes = [(i,name,q,((x-trim)*scale,(y-trim)*scale,w*scale,h*scale))
             for i,name,q,(x,y,w,h) in expected]
    start = time.perf_counter()
    stacks = rec.scan(pic, {}, [])
    ms = (time.perf_counter()-start)*1000
    cards, extra = score_scan(stacks,boxes)
    return dict(view=view, serial=serial, split=data.split[expected[0][0]], dpi=scale,
                trim=trim, cards=cards, extra=len(extra),
                extra_names=sum(bool(s.name) for s in extra),
                extra_auto=sum(bool(s.name and s.qty) for s in extra), ms=round(ms,3))


def scans(data, indices, view, limit, font):
    # Use a separate layout order within each split. Titled scenes emphasize
    # duplicate sprites, and no view of a held-out item goes into development.
    order = sorted(indices, key=lambda i:digest(f'screen-v1/{i}'))
    if view == 'titles':
        order.sort(key=lambda i:len(data.aliases[i])==1)
    count = {'inventory':7, 'mail':6, 'titles':3}[view]
    for serial in range(min(limit, len(order)//count)):
        ids = order[serial*count:(serial+1)*count]
        image,expected = scene(data,ids,view,serial,font)
        for scale,trim in ((.67,0),(.8,5),(1,0),(1.125,9),(1.5,4),(2,9)):
            yield scan_variant(data,image,expected,view,serial,scale,trim)


def stretched_scans(data, indices, limit):
    """Separate full-frame stress set with no reused standard screenshot items."""
    standard = sorted(indices, key=lambda i:digest(f'screen-v1/{i}'))
    titles = sorted(standard, key=lambda i:len(data.aliases[i])==1)
    families = family_ids(data.ids,data.names,data.icons)
    used = {families[i] for i in standard[:12*7]+titles[:12*3]}
    pool = sorted(indices,key=lambda i:digest(f'proportions-v1/{data.ids[i]}'))
    order = reserve_families(pool,families,used)
    for serial in range(min(limit, len(order)//13)):
        for view, offset, count in (('mail',0,6),('inventory',6,7)):
            first = serial*13+offset
            ids = order[first:first+count]
            image, expected = scene(data,ids,view,serial,stretched=True)
            for scale,trim in ((.67,0),(.9,7),(1.25,3),(1.75,9)):
                yield scan_variant(data,image,expected,view,serial,scale,trim)


def counts():
    """Compare the counter independently, without using item guesses."""
    with rec.ocr_engines() as (_,digits):
        digits.SetVariable('tessedit_char_whitelist','0123456789xX')
        for mail in (False,True):
            for q in QUANTITIES:
                tile = Image.new('RGB',(74,76),BACKGROUND)
                counter(tile,q,mail)
                for scale in SCALES:
                    im = np.asarray(tile.resize(tuple(round(d*scale) for d in tile.size)))
                    start = time.perf_counter()
                    ans = (rec.mail_count(im,digits) if mail else
                           rec.inventory_quantity(im,digits,len(im),True)[0])
                    ms = (time.perf_counter()-start)*1000
                    yield dict(view='mail' if mail else 'inventory', dpi=scale,
                               expected=q, answer=ans, ms=round(ms,3),
                               outcome='correct' if ans==q else 'wrong' if ans else 'miss')


def negatives(data, indices, limit):
    """Probe the template readers with absent markers, empty slots and percentages."""
    rng = random.Random(771096)
    for tag in ('plain','percent','empty','plain-mail'):
        for _ in range(limit):
            i = rng.choice(indices)
            tile = Image.new('RGB',(74,76),BACKGROUND)
            art = data.artwork(i).resize((rng.randint(46,71),rng.randint(48,74)))
            tile.paste(art,((74-art.width)//2,(76-art.height)//2),art.getchannel('A'))
            q = 1+rng.randrange(99)
            mail = tag=='plain-mail'
            if tag!='empty':
                draw = ImageDraw.Draw(tile)
                for j,c in enumerate(str(q)):
                    left = 66-9*(len(str(q))-j) if mail else 63-8*(len(str(q))-j)
                    draw.line([(left+u,57+v) if mail else (left+round(u*6/7),7+round(v*.8))
                               for u,v in DIGITS[c]], '#eeeeee')
                if tag=='percent':
                    draw.line((64,15,70,7),'white')
                    draw.ellipse((64,7,66,9),outline='white')
                    draw.ellipse((68,13,70,15),outline='white')
            scale = rng.choice(SCALES)
            im = np.asarray(tile.resize(tuple(round(k*scale) for k in tile.size)))
            unit = None if mail else len(im)
            start = time.perf_counter()
            value = rec.raster_count(im,unit)
            # This reader is absent on 2.33. Test both even on an early match.
            retry = None
            if hasattr(rec,'counter_fallback'):
                retry = rec.counter_fallback(im,unit,rec.counter_pixels(im,unit))
            ms = (time.perf_counter()-start)*1000
            yield dict(view=tag, split=data.split[i], i=i, dpi=scale, ms=round(ms,3),
                       value=value,retry=retry,outcome='wrong' if value or retry else 'clear')


def scan_stats(row):
    stats = Counter(scans=1,extra=row['extra'],extra_auto=row['extra_auto'],
                    extra_names=row['extra_names'])
    for j,card in enumerate(row['cards']):
        stats['cards'] += 1
        if not card['found']:
            continue
        stats['segmented'] += 1
        stats['ordered'] += int(card['position']==j)
        qty = card['qty']==card['expected']
        stats['quantity'] += int(qty)
        stats['wrong_qty'] += int(bool(card['qty']) and not qty)
        stats['manual'] += int(not card['answer'] and not card['choice'])
        stats['name'] += int(card['correct'])
        stats['wrong_name'] += int(bool(card['answer']) and not card['correct'])
        stats['choice'] += int(card['choice'])
        stats['top5'] += int(card['top5'])
        stats['options'] += card['options']
        stats['joint'] += int(qty and card['correct'])
        stats['wrong_joint'] += int(bool(card['qty'] and card['answer']) and
                                    not (qty and card['correct']))
        stats['assisted'] += int(qty and (card['correct'] or card['choice']))
    ordered = not row['extra'] and stats['ordered']==stats['cards']
    stats['exact_scan'] = int(ordered and stats['joint']==stats['cards'])
    stats['assisted_scan'] = int(ordered and stats['assisted']==stats['cards'])
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['icons','stress','inventory','mail','titles',
                                         'counts','overlay','negatives','resampled','stretched'])
    parser.add_argument('--split', choices=['dev','holdout','all'], default='dev')
    parser.add_argument('--source', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--font', type=Path, help='Cyrillic TTF for the titles suite')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.suite=='titles' and not args.font:
        parser.error('titles requires --font')
    if args.suite in ('inventory','mail','titles','resampled','stretched') and args.split=='all':
        parser.error('run each split separately to keep screenshots independent')
    rec.cv.setNumThreads(1)
    if args.suite=='counts':
        rows = counts()
    else:
        data = Catalogue(args.source)
        indices = [i for i,split in enumerate(data.split) if args.split in (split,'all')]
        if args.suite=='negatives':
            rows = negatives(data,indices,args.limit or 400)
        elif args.suite=='stretched':
            rows = stretched_scans(data,indices,args.limit or 8)
        elif args.suite=='resampled':
            rows = resampled(data,indices,args.limit or 1400)
        elif args.suite in ('icons','stress','overlay'):
            indices.sort(key=lambda i:digest(f'order-v1/{i}'))
            indices = indices[:args.limit]
            print('Entries:', len(indices), 'using original PNG:', sum(i in data.files for i in indices),
                  flush=True)
            rows = (overlay(data,indices) if args.suite=='overlay' else
                    icons(data, indices, args.suite=='stress'))
        else:
            from PIL import ImageFont
            font = ImageFont.truetype(str(args.font),12) if args.font else None
            rows = scans(data, indices, args.suite, args.limit or 12, font)
    stats = Counter()
    times = []
    output = args.output.open('w', encoding='utf8') if args.output else None
    try:
        for row in rows:
            if 'cards' in row:
                stats.update(scan_stats(row))
            else:
                stats[row['outcome']] += 1
                if args.suite in ('icons','stress') and not row['answer']:
                    stats['top5'] += int(data.names[row['i']] in row['options'][:5])
                    stats['options'] += len(row['options'])
            times.append(row['ms'])
            if output:
                print(json.dumps(row,ensure_ascii=False), file=output)
    finally:
        if output:
            output.close()
    print(dict(stats))
    def ratio(hits, total):
        return f'{100*hits/total:.2f}%' if total else 'n/a'

    if stats['cards']:
        hits = stats['joint']
        attempts = hits+stats['wrong_joint']+stats['extra_auto']
        print('Joint precision',ratio(hits,attempts),'recall',ratio(hits,stats['cards']),
              'exact scans',ratio(stats['exact_scan'],stats['scans']),
              'assisted scans',ratio(stats['assisted_scan'],stats['scans']))
    if args.suite in ('icons','stress'):
        hits = stats['auto']
        print('Precision',ratio(hits,hits+stats['wrong']),'recall',ratio(hits,len(times)),
              'correct auto or choice',ratio(hits+stats['choice'],len(times)))
    if times:
        print('Mean / p50 / p95 (ms):',np.round([np.mean(times),*np.percentile(times,[50,95])],2))


if __name__ == '__main__':
    main()
