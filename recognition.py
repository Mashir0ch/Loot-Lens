from functools import lru_cache
from contextlib import contextmanager
from threading import local
from dataclasses import dataclass
from pathlib import Path
import re
import json
import difflib

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from tesserocr import PyTessBaseAPI, PSM

ROOT = Path(__file__).resolve().parent
ITEMS = json.loads((ROOT / 'items.json').read_text('utf8'))
ITEMS.update(gift1='Огромный подарок', gift2='Большой подарок')
NAMES = sorted(set(ITEMS.values()))
COUNT = re.compile(r'(?<![.,0-9])(\d{1,7})\s*[xх×ХX]|[xх×ХX]\s*(\d{1,7})\b')


@lru_cache(maxsize=16384)
def norm(s):
    return re.sub('[^0-9а-яa-z]', '', s.lower().replace('ё', 'е'))


def number(s):
    match = COUNT.search(s)
    if match:
        return int(match[1] or match[2]) or None


def locked_empty(tile):
    """Recognize the repeating diagonal background of an unused locked slot."""
    h, w = tile.shape[:2]
    if min(h,w) < 28:
        return False
    inner = tile[4:-4,4:-4]
    gray = cv.cvtColor(inner,cv.COLOR_RGB2GRAY).astype(np.float32)
    if np.mean(np.ptp(inner,axis=2)>14) > .015 or np.mean(gray>135) > .004:
        return False
    # At capture edges the lock can be off-centre, and several partial
    # slots can share a crop. Measure stripe direction locally so changes
    # of phase across slot boundaries do not cancel the pattern.
    background = (gray >= 18) & (gray <= 80)
    if background.mean() >= .78:
        horizontal = background[:,1:] & background[:,:-1]
        diagonal = background[1:,:-1] & background[:-1,1:]
        across = np.abs(gray[:,1:] - gray[:,:-1])[horizontal]
        along = np.abs(gray[1:,:-1] - gray[:-1,1:])[diagonal]
        if (np.mean(across >= 5) > .12 and
                np.mean(along >= 5) < .24 * np.mean(across >= 5)):
            return True
    y,x = np.indices(gray.shape)
    outside = (abs(x-gray.shape[1]/2)>w*.15) | (abs(y-gray.shape[0]/2)>h*.18)
    diagonal = (x+y)[outside]
    values = gray[outside]
    profile = np.bincount(diagonal,weights=values)/np.maximum(1,np.bincount(diagonal))
    predicted = profile[diagonal]
    if np.std(predicted) < 3 or np.mean(np.abs(values-predicted)>6) > .08:
        return False
    centre = profile[5:-5]
    return any(np.mean(np.abs(centre[p:]-centre[:-p])) < 2.8
               for p in range(4,min(20,len(centre)//3)))


def occupied(tile):
    # Reject empty cells and the thin rules along their edges.
    h, w = tile.shape[:2]
    if min(w, h) < 14:
        return False
    if locked_empty(tile):
        return False
    inner = tile[3:-3, 3:-3]
    gray = cv.cvtColor(inner, cv.COLOR_RGB2GRAY)
    return np.count_nonzero(gray > 110) >= 12 or gray.std() > 12


def strips(gray, *, vertical=True):
    # A thin, partially broken line can still delimit two cells.
    dark = (gray < 25).mean(axis=0)
    # A downsampled one-pixel divider may lighten as it straddles two columns.
    if vertical:
        contrast = cv.morphologyEx(gray,cv.MORPH_BLACKHAT,np.ones((1,5),np.uint8))
        dark = np.maximum(dark, ((gray<31)&(contrast>=7)).mean(axis=0))
    indices = np.flatnonzero(dark > .74)
    cuts = [0]
    for group in np.split(indices, np.where(np.diff(indices) > 2)[0]+1):
        if len(group) and len(group) <= 7:
            cuts.append(int(np.median(group)))
    cuts.append(gray.shape[1])
    return [(a,b) for a,b in zip(cuts,cuts[1:]) if b-a >= 27]


def variable_boxes(im, gray):
    # Split on real separators even if an item occupies several inventory slots.
    # After each cut a partial separator may span the full width of a subregion.
    boxes = []
    skipped_lock = False
    pending = [(0, 0, gray.shape[1], gray.shape[0])]
    while pending:
        l,t,r,b = pending.pop()
        region = gray[t:b,l:r]
        columns = strips(region)
        rows = strips(region.T,vertical=False)
        if len(columns) > 1:
            pending.extend((l+x,t,l+y,b) for x,y in columns)
        elif len(rows) > 1:
            pending.extend((l,t+x,r,t+y) for x,y in rows)
        else:
            if columns:
                l,r = l+columns[0][0], l+columns[0][1]
            if rows:
                t,b = t+rows[0][0], t+rows[0][1]
            if occupied(im[t:b,l:r]):
                boxes.append((l,t,r-l,b-t))
            elif not skipped_lock:
                skipped_lock = locked_empty(im[t:b,l:r])
    if len(boxes) > 1 or (boxes and skipped_lock):
        return sorted(boxes,key=lambda box:(round(box[1]/12),box[0]))


def rule_mask(gray):
    # A border is a narrow dark or light line between two background regions.
    values = gray.astype(np.int16)
    middle = values[:,2:-2]
    left, right = values[:,:-4], values[:,4:]
    mask = np.zeros_like(gray,dtype=bool)
    mask[:,2:-2] = (((middle < 26) & (middle+9 < np.minimum(left,right))) |
                    ((middle > 100) & (middle-45 > np.maximum(left,right))))
    return mask


def lattice_edges(mask):
    support = mask.mean(axis=0)
    peaks = np.flatnonzero(support >= .27)
    if not peaks.size:
        return None
    lines = []
    for cluster in np.split(peaks,np.flatnonzero(np.diff(peaks)>3)+1):
        if len(cluster)<=5:
            lines.append(int(cluster[support[cluster].argmax()]))
    if len(lines)<2:
        return None
    # Cropping exactly along the outer boundaries hides those two rules.
    # Treat crop edges as weak evidence only when the inner lines agree.
    support = np.append(support,0.0)
    if lines[0]>=30:
        support[0] = .08
        lines.insert(0,0)
    if len(support)-1-lines[-1]>=30:
        support[-1] = .08
        lines.append(len(support)-1)
    # Prefer the largest pitch supported by multiple consecutive grid lines.
    best = None
    for start, stop in zip(lines,lines[1:]):
        step = stop-start
        if not 30<=step<=240:
            continue
        indices = np.rint((np.array(lines)-start)/step).astype(int)
        fit = np.abs(np.array(lines)-start-indices*step) <= max(3,step*.055)
        matched = np.array(lines)[fit]
        if len(matched)<3 or np.count_nonzero(support[matched]>.25)<2:
            continue
        score = sum(support[matched]) + .03*len(matched)
        if best is None or score>best[0]:
            best = score,matched,indices[fit]
    if best is None:
        return None
    _,matched,indices = best
    pitch = (matched[-1]-matched[0])/(indices[-1]-indices[0])
    edges = [0]
    for i in range(indices[0],indices[-1]+1):
        expected = round(matched[0]+pitch*(i-indices[0]))
        lo,hi = max(0,expected-3),min(len(support),expected+4)
        line = lo+int(support[lo:hi].argmax())
        edges.append(line if support[line]>.10 else expected)
    edges.append(len(support)-1)
    return edges,pitch


def local_cards(im,gray):
    # A separator may stop at a larger item. Test each side of each slot
    # locally before combining slots into rectangular inventory cards.
    if min(gray.shape)<82:
        return None
    vertical = rule_mask(gray)
    horizontal = rule_mask(gray.T)
    across,down = lattice_edges(vertical),lattice_edges(horizontal)
    if across is None or down is None:
        return None
    xs,dx = across
    ys,dy = down
    if abs(dx/dy-74/76)>.095:
        return None
    if max(np.diff(xs))>1.3*dx or max(np.diff(ys))>1.3*dy:
        return None
    return join_slots(im,vertical,horizontal,xs,ys,dx,dy,require_wide=True)


def join_slots(im,vertical,horizontal,xs,ys,dx,dy,require_wide=False):
    slots = {(i,j) for i in range(len(xs)-1) for j in range(len(ys)-1)
             if xs[i+1]-xs[i]>.66*dx and ys[j+1]-ys[j]>.66*dy}

    def separated(mask,at,start,end):
        segment = mask[start+4:end-4,max(0,at-2):at+3]
        return segment.mean(axis=0).max()>.54

    boxes = []
    wide = False
    while slots:
        pending = [slots.pop()]
        region = set(pending)
        while pending:
            i,j = pending.pop()
            for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if (a,b) not in slots:
                    continue
                if i!=a:
                    border = separated(vertical,xs[max(i,a)],ys[j],ys[j+1])
                else:
                    border = separated(horizontal,ys[max(j,b)],xs[i],xs[i+1])
                if not border:
                    slots.remove((a,b))
                    pending.append((a,b))
                    region.add((a,b))
        cols,rows = zip(*region)
        width = max(cols)-min(cols)+1
        height = max(rows)-min(rows)+1
        if width*height != len(region):
            return None
        l,r = xs[min(cols)],xs[max(cols)+1]
        t,b = ys[min(rows)],ys[max(rows)+1]
        if occupied(im[t:b,l:r]):
            boxes.append((l,t,r-l,b-t))
            wide |= width>1
    if not require_wide or (wide and boxes):
        return sorted(boxes,key=lambda box:(box[1],box[0]))


def inventory_panels(im, gray):
    """Locate independent inventory grids, including panels inside a larger capture."""
    if min(gray.shape) < 140:
        return
    def dark_rules(values):
        contrast = cv.morphologyEx(values,cv.MORPH_BLACKHAT,np.ones((1,7),np.uint8))
        return ((values<27) & (contrast>6)) | ((values<36) & (contrast>15))

    vertical = dark_rules(gray)
    runs = cv.dilate(vertical.astype('uint8'),np.ones((1,3),np.uint8))
    runs = cv.morphologyEx(runs, cv.MORPH_CLOSE, np.ones((15,1),np.uint8))
    runs = cv.morphologyEx(runs, cv.MORPH_OPEN, np.ones((65,1),np.uint8))
    stats = cv.connectedComponentsWithStats(runs)[2][1:]
    # Vertical dividers can start below a large item, but normally all end
    # at the same bottom edge. Keep separate panels even on the same row.
    lines = sorted((x+(w-1)//2, y, y+h) for x,y,w,h,_ in stats.tolist() if w<=8)
    if len(lines)<4 or len(lines)>180:
        return
    horizontal = dark_rules(gray.T)
    # A coloured rarity stripe may have low luminance and replace the black rule.
    peak = im.max(2).T.astype(np.int16)
    horizontal[:,2:-2] |= (peak[:,2:-2] > 70) & (
        peak[:,2:-2] > np.maximum(peak[:,:-4],peak[:,4:])+22)
    panels = []
    for i,(left,_,end) in enumerate(lines):
        if any(l <= left < r and abs(b-end)<=5 for l,r,b in panels):
            continue
        row = [(x,y) for x,y,b in lines[i:] if abs(b-end)<=5]
        if len(row)<4:
            continue
        step = row[1][0]-left
        if not 36 <= step <= 230:
            continue
        xs = [left]
        starts = [row[0][1]]
        for x,y in row[1:]:
            j = round((x-left)/step)
            if j not in (len(xs),len(xs)+1) or abs(x-left-j*step)>max(4,step*.06):
                break
            if j>len(xs):
                # Bridge a lost divider only if a real line is still visible
                # across part of the panel at the predicted position.
                mid = (xs[-1]+x)//2
                segment = vertical[max(y,starts[-1]):end,mid-2:mid+3]
                if not segment.size or segment.any(1).mean()<.25:
                    break
                xs.append(mid)
            xs.append(x)
            starts.append(y)
            step = (x-left)/j
        if len(starts)<4:
            continue
        if abs(left-step)<=4:
            xs = (0,*xs)
            left = 0
        if abs(xs[-1]+step-gray.shape[1])<=4:
            xs = (*xs,gray.shape[1])
        dy = step*76/74
        start = min(starts)
        if end-start < 2.7*dy or sum(y<=start+dy*.12 for y in starts)<2:
            continue
        # Refine the upper edge and each row independently. Rounding the
        # pitch once and adding it repeatedly drifts on fractional UI scales.
        support = horizontal[left:xs[-1]].mean(axis=0)
        ys = []
        for j in range(round((end-start)/dy)+1):
            predicted = start+round(j*dy)
            margin = max(4,round(dy*.055))
            lo,hi = max(0,predicted-margin),min(len(support),predicted+margin+1)
            if hi<=lo or predicted>end+margin:
                break
            pos = lo+int(support[lo:hi].argmax())
            if support[pos]<.22:
                pos = min(predicted,end)
            elif pos and gray[pos,left:xs[-1]].mean()>60:
                pos += 1
            ys.append(pos)
        if len(ys)<3 or sum(support[max(0,y-3):y+4].max()>.42 for y in ys)<2:
            continue
        if end-ys[-1] > .89*dy:
            ys.append(end)
        boxes = join_slots(im,vertical,horizontal,xs,ys,step,dy)
        if boxes is not None:
            panels.append((left,xs[-1],end))
            yield boxes,dy


def grid_boxes(im, manual=None):
    if manual:
        if isinstance(manual[0],int):
            cols, rows = manual
            xs = np.linspace(0, im.shape[1], cols+1).round().astype(int).tolist()
            ys = np.linspace(0, im.shape[0], rows+1).round().astype(int).tolist()
        else:
            xs,ys = manual
        return [(l,t,r-l,b-t) for t,b in zip(ys,ys[1:]) for l,r in zip(xs,xs[1:])
                if occupied(im[t:b,l:r])]
    gray = cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    local = local_cards(im,gray)
    if local:
        return local
    columns = strips(gray)
    if len(columns) < 3:
        return variable_boxes(im,gray)
    widths = [b-a for a,b in columns]
    pitch = np.median(widths)
    columns = [(a,b) for a,b in columns if b-a > pitch*.48 or (a>0 and b<gray.shape[1])]
    if not 30 <= pitch <= 300 or any(abs(b-a-pitch) > .14*pitch for a,b in columns):
        return variable_boxes(im,gray)
    cells = []
    step = pitch*76/74
    for l,r in columns:
        strip = gray[:,l+3:r-3]
        # Merge a dark rule with its adjacent quality / weight border.
        density = np.maximum((strip < 17).mean(1), (strip > 102).mean(1))
        cuts = [0]
        for y in np.flatnonzero(density > .69):
            y = int(y)
            if y < step*.24:
                cuts[0] = y
            elif y-cuts[-1] > step*.68:
                cuts.append(y)
            elif y-cuts[-1] < 5:
                cuts[-1] = y
        if gray.shape[0]-cuts[-1] >= .56*step:
            cuts.append(gray.shape[0])
        for t,b in zip(cuts,cuts[1:]):
            # Only split a tall cell when a second quantity is visible.
            rows = max(1,round((b-t)/step))
            if rows > 1:
                parts = np.linspace(t,b,rows+1).round().astype(int).tolist()
                marks = [np.count_nonzero(strip[a+3:a+round(.28*step),-round(.58*pitch):] > 145)
                         for a in parts[:-1]]
                if sum(n>=13 for n in marks)<2:
                    parts = [t,b]
            else:
                parts = [t,b]
            for top,bottom in zip(parts,parts[1:]):
                if occupied(im[top:bottom,l:r]):
                    cells.append((l,top,r-l,bottom-top))
    return sorted(cells,key=lambda box:(round(box[1]/12),box[0])) or None


def tight_counter(tile):
    # Isolate the right-aligned pale digits, excluding long rarity lines.
    h,w = tile.shape[:2]
    crop = tile[:max(10,round(h*.33)), max(0,w-max(60,round(h*.82))):]
    mask = ((crop.min(2) > 119) & (np.ptp(crop,axis=2) < 52)).astype('uint8')
    mask[mask.mean(1) > .67] = 0
    stats = cv.connectedComponentsWithStats(mask,connectivity=8)[2][1:]
    glyphs = [(x,y,a,b) for x,y,a,b,n in stats.tolist()
              if 3 <= b <= max(18,h*.23) and a <= 1.65*b and n >= 4]
    if not glyphs:
        return
    x,y,a,b = max(glyphs,key=lambda g:g[0]+g[2])
    if mask.shape[1]-x-a > max(10,w*.12):
        return
    group = [g for g in glyphs if abs(g[1]+g[3]-y-b) <= max(3,b*.38)]
    left = x
    for gx,gy,gw,gh in sorted(group,reverse=True):
        if left-gx-gw > max(4,b*.65):
            break
        left = min(gx,left)
    if left == x and a < b*1.1:
        return
    top = min(g[1] for g in group if g[0]>=left)
    bottom = max(g[1]+g[3] for g in group if g[0]>=left)
    return crop[max(0,top-1):bottom+1,max(0,left-1):x+a+1]


def cards(im):
    gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    best = []
    for threshold in (12, 19, 25):
        mask = (gray > threshold).astype('uint8')
        stats = cv.connectedComponentsWithStats(mask, connectivity=4)[2][1:]
        boxes = []
        for x, y, w, h, area in stats.tolist():
            if min(w, h) < 30 or max(w/h, h/w) > 5 or area < w*h*.61:
                continue
            if w*h > gray.size*.95:
                continue
            roi = gray[y:y+h, x:x+w]
            if np.sum(roi > 110) >= 16 or roi.std() > 13:
                boxes.append((x, y, w, h))
        if len(boxes) > len(best):
            best = boxes
    return sorted(best, key=lambda b: (round(b[1]/10), b[0]))


def text_image(im):
    a = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    zoom = min(4, 5000/max(a.shape))
    a = cv.resize(a, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC)
    if np.median(a) < 135:
        a = 255-a
    contrast = np.clip((a.astype(float)-65)*1.6, 0, 255).astype('uint8')
    return ImageOps.expand(Image.fromarray(contrast), 12, 255)


def signature(tile):
    # Exclude changing count, weight, frame and corner badges.
    image = cv.resize(tile, (48, 48), interpolation=cv.INTER_AREA)
    return image[11:37, 5:43].astype(np.float32)


def aligned_sample(tile, samples):
    """Match the central artwork when extra space changes the card height."""
    h, w = tile.shape[:2]
    ranked = {}
    for name, aspect, _, original in samples:
        ratio = (w/h)/aspect
        if not .78 <= ratio <= 1.28:
            continue
        # Scale from width only. Match in either direction so both a padded
        # saved sample and a padded new capture are supported.
        oh, ow = original.shape[:2]
        height = round(h*ow/w)
        if min(ow,oh,height) < 24:
            continue
        resized = cv.resize(tile, (ow,height), interpolation=cv.INTER_AREA)
        short, tall = sorted((original,resized), key=len)
        margin = len(short)//4
        side = ow//9
        ref = short[margin:-margin,side:-side]
        if ref.std() < 12:
            continue
        region = tall[margin-2:len(tall)-margin+2,side-2:ow-side+2]
        scores = cv.matchTemplate(region,ref,cv.TM_CCOEFF_NORMED)
        _,score,_,(x,y) = cv.minMaxLoc(scores)
        if score < .94:
            continue
        match = region[y:y+len(ref),x:x+ref.shape[1]]
        error = cv.norm(ref,match,cv.NORM_L1)/ref.size
        if error < 9:
            ranked[name] = min(error,ranked.get(name,255))
    names = sorted(ranked,key=ranked.get)
    if names and (len(names)==1 or ranked[names[1]]-ranked[names[0]] >= 2):
        return names[0]


def similar(tile, samples):
    if not samples:
        return None
    current = signature(tile)
    if current.std()<5:
        return None
    h,w = tile.shape[:2]
    candidates = []
    for name,aspect,saved,_ in samples:
        if abs(w/h/aspect-1)<=.14:
            error = np.mean(np.abs(current-saved))
            if error<36:
                candidates.append((error,name,saved))
    if not candidates:
        return None
    # Compare like-sized central artwork after translation and zoom. This
    # prevents two mostly dark thumbnails winning solely on background colour.
    by_name = {}
    shortlist = sorted(candidates,key=lambda row:row[0])[:16]
    for scale in (1,.92,1.08):
        matrix = cv.getRotationMatrix2D((18.5,12.5),0,scale)
        pic = current if scale==1 else cv.warpAffine(current,matrix,(38,26))
        core = pic[4:-4,5:-5]
        textured = core.std(axis=(0,1)).max()>4
        for error,name,saved in shortlist:
            if error<2 or not textured:
                # A spatially constant template has no meaningful correlation.
                score = 1-error/150
            else:
                corr = cv.matchTemplate(saved,core,cv.TM_CCOEFF_NORMED)
                _,score,_,(x,y) = cv.minMaxLoc(corr)
                if score<.9:
                    continue
                other = saved[y:y+18,x:x+28]
                delta = cv.norm(other,core,cv.NORM_L1)/core.size
                if delta>11:
                    continue
                score -= delta*.004
            by_name[name] = max(score,by_name.get(name,0))
    ranked = sorted(by_name,key=by_name.get,reverse=True)
    if not ranked or by_name[ranked[0]]<.934:
        return None
    if len(ranked)>1 and by_name[ranked[0]]-by_name[ranked[1]]<.025:
        return None
    return ranked[0]


def find_saved(im, samples, boxes):
    # Recover learned cards even where the screenshot lacks closed cell borders.
    if not samples:
        return boxes
    heights = [h for _, _, _, h in boxes]
    gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    candidates = []
    for name, _, _, original in samples:
        h, w = original.shape[:2]
        if h < 20 or w < 20:
            continue
        if heights and len(boxes) > 2:
            scales = [1]
        else:
            scales = [1, .8, 1.25, 1.5]
        for scale in scales:
            width, height = round(w*scale), round(h*scale)
            if width > im.shape[1]+4 or height > im.shape[0]+4:
                continue
            left, top = width//8, height//4
            tile = cv.resize(original,(width,height))
            ref = cv.cvtColor(tile[top:height-top,left:width-left],cv.COLOR_RGB2GRAY)
            if ref.std() < 7:
                continue
            scores = cv.matchTemplate(gray,ref,cv.TM_CCOEFF_NORMED)
            peaks = (scores > .94) & (scores == cv.dilate(scores, np.ones((9,9),np.uint8)))
            for y,x in np.argwhere(peaks)[:250]:
                l = max(0,int(x)-left)
                t = max(0,int(y)-top)
                crop = im[t:t+height,l:l+width]
                if similar(crop,samples) == name:
                    candidates.append((float(scores[y,x]),(l,t,crop.shape[1],crop.shape[0])))
    for _,box in sorted(candidates,reverse=True):
        if not any(overlaps(existing,box) for existing in boxes):
            boxes.append(box)
    return sorted(boxes,key=lambda box:(round(box[1]/10),box[0]))


def overlaps(a,b):
    x,y,w,h = a
    l,t,u,v = b
    area = max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return area > .65*min(w*h,u*v)


@dataclass
class Stack:
    image: Image.Image
    name: str
    qty: int | None
    source: str
    box: tuple
    candidates: tuple = ()


def stack_picture(stack):
    # Preserve the projectile tip and the colour of the ammo badge.
    # Mask numbers, weight and the thin coloured frame.
    thumb = cv.resize(np.asarray(stack.image), (48,48), interpolation=cv.INTER_AREA)
    picture = thumb.astype(np.float32)
    background = np.median(picture[4:38,2:46],axis=(0,1))
    picture -= background
    picture[:3] = 0
    picture[:15,18:] = 0
    picture[37:] = 0
    picture[:,:3] = 0
    picture[:,45:] = 0
    return picture


def identical_art(first, second):
    if first.std() < 5 or second.std() < 5:
        return False
    # Compare only the shared central region and allow a small crop offset.
    reference = first[2:-2,2:-2]
    scores = cv.matchTemplate(second,reference,cv.TM_CCORR_NORMED)
    _,score,_,(x,y) = cv.minMaxLoc(scores)
    if score < .969:
        return False
    delta = np.abs(reference-second[y:y+44,x:x+44])
    return np.count_nonzero(delta.max(axis=2)>45) <= 12


def group_stacks(stacks):
    # Confirmed names take precedence. An unknown image must match a single
    # named type unambiguously before it can inherit a saved unit price.
    pictures = {}
    representatives = []
    matches = {}
    if any(not s.name for s in stacks):
        for i, stack in enumerate(stacks):
            pictures[i] = stack_picture(stack)
            width,height = stack.image.size
            for index in representatives:
                w,h = stacks[index].image.size
                if abs(width*h/(height*w)-1) > .09:
                    continue
                if identical_art(pictures[index], pictures[i]):
                    matches[index].append(i)
                    break
            else:
                representatives.append(i)
                matches[i] = [i]
    visual_keys = {}
    for representative, indices in matches.items():
        names = {stacks[i].name for i in indices if stacks[i].name}
        for i in indices:
            stack = stacks[i]
            if stack.name:
                continue
            if len(names)==1:
                name = next(iter(names))
                if not stack.candidates or name in stack.candidates:
                    stack.name = name
                    stack.source = 'Та же иконка'
                    stack.candidates = ()
                    continue
            visual_keys[i] = representative
    groups = {}
    for i,stack in enumerate(stacks):
        groups.setdefault(stack.name or visual_keys[i],[]).append(i)
    return list(groups.values())


def read(engine, pic, mode=PSM.SINGLE_LINE):
    engine.SetPageSegMode(mode)
    engine.SetImage(text_image(pic))
    return engine.GetUTF8Text().strip()


def counter_on_art(tile):
    # A bright fold or highlight adjoining the digits can look like a leading
    # digit to grayscale OCR. Text is neutral even on a coloured inventory icon.
    h, w = tile.shape[:2]
    band = tile[:max(14, round(min(h,w)*.29)), -round(w*.72):]
    light = band.min(axis=2).astype(np.int16)
    chroma = np.ptp(band, axis=2).astype(np.int16)
    if np.count_nonzero((light > 90) & (chroma > 15)) < 6:
        return
    ink = light - 3*chroma
    # Ignore the top rarity rule, regardless of its colour.
    ink[(ink > 108).mean(axis=1) > .72] = 0
    mask = ink > 103
    mask[:max(1, round(len(mask)*.06))] = False
    columns = np.flatnonzero(mask.any(axis=0))
    if not columns.size or mask.shape[1]-columns[-1] > max(9, len(mask)*.52):
        return
    # Keep the entire right-aligned run, including thin or broken leading ones.
    gaps = np.flatnonzero(np.diff(columns) > max(5, len(mask)*.28))
    left = columns[gaps[-1]+1] if gaps.size else columns[0]
    right = columns[-1]+1
    rows = np.flatnonzero(mask[:,left:right].any(axis=1))
    top, bottom = rows[0], rows[-1]+1
    if bottom-top < 5 or right-left < 6 or left == 0:
        return
    area = ink[max(0,top-1):bottom+1, max(0,left-1):right+1]
    clean = np.clip((area-90)*1.8+30, 20, 255).astype(np.uint8)
    return np.repeat(clean[:,:,None], 3, axis=2)


def has_durability(tile, digits, unit):
    """Check a right-aligned percentage before treating it as one piece of gear."""
    h,w = tile.shape[:2]
    band = tile[round(.026*unit):round(.265*unit),max(0,w-round(.62*unit)):]
    if min(band.shape[:2])<5:
        return False
    rows,cols = np.where((band.min(2)>112)&(np.ptp(band,axis=2)<42))
    # A short multiplication sign is easily misread as a percent sign.
    if len(cols)<8 or np.ptp(cols)<unit*.23 or np.ptp(rows)<unit*.08:
        return False
    if np.ptp(rows[cols>=cols.max()-unit*.09]) < np.ptp(rows)*.79:
        return False
    digits.SetVariable('tessedit_char_whitelist','0123456789xX%')
    try:
        for pic in (band,cv.resize(band,(47,18),interpolation=cv.INTER_CUBIC)):
            text = read(digits,pic).replace(' ','')
            if re.fullmatch(r'[0-9]{1,3}%',text) and int(text[:-1])<=100:
                return True
            if number(text):
                return False
    finally:
        digits.SetVariable('tessedit_char_whitelist','0123456789xX')
    return False


@lru_cache(maxsize=1)
def inventory_templates():
    # The UI font has a short trailing x. Render thin outlines at the
    # common integer raster sizes, including the one-pixel character gap.
    templates = []
    for width in (7,8):
        for height in (9,10,11):
            glyphs = []
            for ch in '0123456789x':
                a = np.zeros((height+2,width+2),np.uint8)
                if ch=='x':
                    cv.line(a,(1,4),(width,height),255)
                    cv.line(a,(width,4),(1,height),255)
                else:
                    points = [(1+round(x*(width-1)/7),1+round(y*(height-1)/10))
                              for x,y in MAIL_STROKES[ch]]
                    cv.polylines(a,[np.array(points,np.int32)],False,255)
                glyphs.append(cv.GaussianBlur(a,(3,3),.65))
            group = np.array(glyphs,np.float32).reshape(11,-1)
            group -= group.mean(1,keepdims=True)
            group /= np.linalg.norm(group,axis=1,keepdims=True)
            templates.append((width,height,group))
    return templates


def outline_count(tile,unit):
    """Match the entire run backwards from x, using one baseline and pitch."""
    h,w = tile.shape[:2]
    crop = tile[:round(unit*.30),-round(min(unit*.91,w*.88)):].astype(np.int16)
    if min(crop.shape[:2])<5:
        return
    ink = np.clip(crop.min(2)-np.ptp(crop,axis=2)*2-57,0,180).astype(np.uint8)
    scale = 76/unit
    ink = cv.resize(ink,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    if ink.shape[0]<14 or ink.shape[1]<24:
        return
    ink[(ink>60).mean(1)>.75] = 0
    ink[:2] = 0
    gray = cv.GaussianBlur(ink,(3,3),.55).astype(np.float32)
    guesses = {}
    for width,height,templates in inventory_templates():
        pitch = width+1
        windows = np.lib.stride_tricks.sliding_window_view(gray,(height+2,width+2))[1:10]
        patches = windows.reshape(*windows.shape[:2],-1)
        patches = patches-patches.mean(2,keepdims=True)
        patches /= np.maximum(1,np.linalg.norm(patches,axis=2,keepdims=True))
        scores = patches@templates.T
        suffix = scores[:,-9:,10]
        y,x = np.unravel_index(suffix.argmax(),suffix.shape)
        cross = suffix[y,x]
        if cross<.72:
            continue
        x += scores.shape[1]-9
        digits = ''
        strengths = []
        margins = []
        while x>=pitch:
            x -= pitch
            if np.count_nonzero(ink[y+2:y+2+height,x+1:x+width+1]>55)<3:
                break
            values = scores[y,x,:10]
            digit = values.argmax()
            best = values[digit]
            margins.append(best-np.partition(values,-2)[-2])
            if best<.61 or margins[-1]<.05:
                digits = ''
                break
            strengths.append(best)
            digits = str(digit)+digits
        if not digits or digits.startswith('0') or len(digits)>7:
            continue
        score = .35*cross+.4*np.mean(strengths)+.25*min(strengths)
        # Do not let a near tie on just one digit (e.g. 6/8) be
        # outvoted by easy digits elsewhere in a long number.
        if score<.91 and min(margins)<.09:
            score = min(score,.82)
        guesses[int(digits)] = max(score,guesses.get(int(digits),0))
    if guesses:
        value = max(guesses,key=guesses.get)
        runner = max((s for q,s in guesses.items() if q!=value),default=0)
        if guesses[value]>=.76 and guesses[value]-runner>=.045:
            return value,guesses[value]


def inventory_quantity(tile,digits,unit,in_panel):
    # A percent sign can be read as x by the digits-only model. Validate it
    # independently when the slot size is known from the surrounding grid.
    if in_panel and has_durability(tile,digits,unit):
        return 1, True
    outline = outline_count(tile,unit)
    if outline and outline[1]>=.83:
        return outline[0], False
    qty = count(tile,digits)
    if outline and (not qty or len(str(qty))<len(str(outline[0]))):
        return outline[0], False
    if in_panel and unit<60:
        # Thin strokes in a reduced slot can give a confident but wrong digit.
        # Replace a reading only when two larger renderings agree.
        def enlarge(scale):
            return cv.resize(tile,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
        if not qty and has_durability(enlarge(2),digits,unit*2):
            return 1, True
        alternate = count(enlarge(1.5),digits)
        if alternate and alternate!=qty and alternate==count(enlarge(2.5),digits):
            qty = alternate
    if not in_panel and not qty and has_durability(tile,digits,unit):
        return 1, True
    return qty, False


def count(tile, digits):
    h, w = tile.shape[:2]
    guesses = []
    clean = counter_on_art(tile)
    if clean is not None:
        # Keep the whole counter together. A second size helps when Tesseract
        # drops slender characters or the multiplication sign on scaled UI.
        ch, cw = clean.shape[:2]
        scaled = cv.resize(clean, (max(1, round(cw*13/ch)), 13), interpolation=cv.INTER_CUBIC)
        for pic, mode in ((clean, PSM.SINGLE_LINE), (clean, PSM.SINGLE_WORD),
                          (scaled, PSM.SINGLE_LINE)):
            text = read(digits, pic, mode)
            value = number(text)
            if value and COUNT.fullmatch(text):
                confidence = digits.MeanTextConf()
                if confidence >= 75:
                    return value
                guesses.append((confidence, value))
        if guesses:
            # Small gaps inside a number can split off its leading digits in
            # tight_counter. Prefer the complete run if its width fits.
            plausible = [(conf, val) for conf, val in guesses
                         if .53 <= (cw-2)/((ch-2)*(len(str(val))+1)) <= 1.03]
            if plausible:
                return max(plausible, key=lambda pair: pair[0])[1]
    corner = tight_counter(tile)
    if corner is not None:
        # White numerals are bright in all three channels, unlike coloured artwork.
        if np.ptp(corner, axis=2).max() > 35:
            neutral = np.repeat(corner.min(axis=2,keepdims=True),3,axis=2)
            value = number(read(digits,neutral,PSM.SINGLE_LINE))
            if value:
                confidence = digits.MeanTextConf()
                if confidence >= 80:
                    return value
                guesses.append((confidence,value))
        for mode in (PSM.SINGLE_LINE, PSM.SINGLE_WORD):
            value = number(read(digits, corner, mode))
            if value:
                confidence = digits.MeanTextConf()
                if confidence >= 80:
                    return value
                guesses.append((confidence,value))
    heights = [round(min(w,h)*.16)+2, 22, 16, 32]
    for height in dict.fromkeys(min(h//3, v) for v in heights):
        corner = tile[:height, max(0, w-max(58, height*3)):]
        value = number(read(digits, corner))
        if value:
            confidence = digits.MeanTextConf()
            if confidence >= 80:
                return value
            guesses.append((confidence,value))
    if guesses:
        return max(guesses,key=lambda pair:pair[0])[1]
    return None


def icon_vector(images):
    # Compare colour and silhouette in the area least affected by UI text.
    middle = images[:, 7:25, 3:29].astype(np.float32)
    middle[:, :6, :4] = 33
    flat = (middle - 33).reshape(len(images), -1)
    lengths = np.sqrt(np.einsum('ij,ij->i',flat,flat))
    return np.ascontiguousarray(flat / np.maximum(lengths[:,None], 1))


@lru_cache(maxsize=1)
def icon_index():
    with np.load(ROOT/'icons.npz',allow_pickle=False) as data:
        names = [ITEMS[key] for key in data['ids']]
        icons = data['images']
    return names, icons, icon_vector(icons)


def icon_scores(tile, titled):
    pic = cv.resize(tile,(32,32),interpolation=cv.INTER_AREA)
    if pic[7:25,3:29].std() < 7:
        return {}
    # Remove small bright labels from the shortlist search, preserving light icons.
    query = pic.copy()
    bright = query.min(axis=2)>156
    if bright.mean()<.14:
        query[bright] = 33
    names, icons, index = icon_index()
    if titled:
        # A category, the title and its shadow can hide the upper third.
        query[:12] = 33
    vector = icon_vector(query[None])[0]
    rough = np.einsum('ij,j->i',index,vector)
    top = np.argpartition(rough,-48)[-48:]
    # Re-score the shortlist, allowing a one-pixel shift from the capture border.
    keep = np.ones((18,26),bool)
    keep[:6,:4] = False
    if titled:
        keep[:5] = False
    if bright.mean()<.14:
        keep &= ~bright[7:25,3:29]
    target = pic[7:25,3:29][keep].astype(np.float32).ravel()-33
    length = np.linalg.norm(target)
    if length < 100:
        return {}
    target /= length
    selected = icons[top]
    best = np.zeros(len(top),np.float32)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            area = selected[:,7+dy:25+dy,3+dx:29+dx]
            data = area[:,keep].reshape(len(top),-1).astype(np.float32)-33
            scores = np.einsum('ij,j->i',data,target)/np.maximum(np.sqrt(np.einsum('ij,ij->i',data,data)),1)
            np.maximum(best,scores,out=best)
    ranked = {}
    for i,score in zip(top,best):
        name = names[i]
        ranked[name] = max(score,ranked.get(name,0))
    return ranked


def pooled_icon_vectors(images):
    # Pool into 4x4 blocks so several offsets can share a compact catalogue.
    blocks = images.reshape(-1,4,4,6,4,3).mean(axis=(2,4),dtype=np.float32)
    vectors = (blocks-33).reshape(len(images),-1)
    return vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1)


@lru_cache(maxsize=1)
def pooled_icon_index():
    return pooled_icon_vectors(icon_index()[1][:,8:24,4:28])


def registered_icons(tile, mail):
    """Shortlist by coarse colour patches, then align details on the original icons."""
    names,icons,_ = icon_index()
    h,w = tile.shape[:2]
    scales = (.52,.59,.66,.73) if mail else (.82,.91,1,1.09)
    views = []
    for scale in scales:
        sx,sy = w*scale/32,h*scale/32
        transform = np.float32([[sx,0,(w-1)/2-15.5*sx],[0,sy,(h-1)/2-15.5*sy]])
        views.append(cv.warpAffine(tile,transform,(32,32),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR,
                                   borderValue=(33,33,33)))
    views = np.stack(views)
    patches = np.concatenate([views[:,8+y:24+y,4+x:28+x]
                              for y in (-2,0,2) for x in (-2,0,2)])
    rough = np.einsum('ij,kj->ki',pooled_icon_index(),pooled_icon_vectors(patches))
    scores = rough.reshape(9,len(views),-1).max(0)
    ranked = {}
    for view,similarity in zip(views,scores):
        crop = view[8:24,6:26].astype(np.float32)
        if crop.std()<7 or crop.std(axis=(0,1)).max()<5:
            continue
        top = np.argpartition(similarity,-24)[-24:]
        refs = icons[top,4:28,2:30].astype(np.float32)
        # Match all candidates at once. Only offsets wholly inside each
        # 24-pixel reference are valid, never the seam between two icons.
        corr = cv.matchTemplate(refs.reshape(-1,28,3),crop,cv.TM_CCOEFF_NORMED)
        windows = corr[np.arange(len(top))[:,None]*24+np.arange(9)]
        dy,dx = np.unravel_index(windows.reshape(len(top),-1).argmax(1),(9,9))
        target = crop-33
        length = np.linalg.norm(target)
        for i,key in enumerate(top):
            y,x = dy[i],dx[i]
            detail = windows[i,y,x]
            if detail<.68:
                continue
            # Correlation handles dimmed items. Retain the colour signal
            # to distinguish variants sharing the same outline.
            match = refs[i,y:y+16,x:x+20]-33
            colour = np.vdot(target,match)/max(length*np.linalg.norm(match),1)
            name = names[key]
            ranked[name] = max(ranked.get(name,0),.65*detail+.35*colour)
    return ranked


def identify_icon(tile, titled=False, mail=False):
    standard = icon_scores(tile,titled)
    # The title covers part of the detail window on large equipment.
    aligned = {} if titled else registered_icons(tile,mail)
    # The two metrics have different scales. Compare runners-up within
    # each method before accepting a label. A strong tie needs manual review.
    def winner(scores):
        if not scores:
            return '',0,0
        first = max(scores,key=scores.get)
        runner = max((value for name,value in scores.items() if name!=first),default=0)
        return first,scores[first],scores[first]-runner

    full,score,gap = winner(standard)
    detail,quality,margin = winner(aligned)
    if score>=.94 and gap>=.012:
        if quality<.91 or (detail==full and margin>=.004):
            return full, ()
    elif quality>=.925 and margin>=.022 and score<.94:
        return detail, ()
    ranked = standard.copy()
    for name,value in aligned.items():
        ranked[name] = max(value,ranked.get(name,0))
    if not ranked:
        return '', ()
    choices = sorted(ranked,key=ranked.get,reverse=True)
    candidates = tuple(n for n in choices[:5] if ranked[n]>=.76 and ranked[n]>=ranked[choices[0]]-.09)
    return '', candidates


# Unit weight verified on the five gift cards. Do not extrapolate to other loot.
GIFT_NAMES = {'скромныйподарок', 'маленькийподарок', 'обычныйподарок',
              'большойподарок', 'огромныйподарок'}


def single_gift_counter(tile):
    # A narrow upright stem before x has no crossbar like 4. Require the
    # whole left side to be clear of additional digits (11x, 41x, ...).
    h,w = tile.shape[:2]
    band = tile[round(h*.045):round(h*.245),round(w*.39):].astype(np.int16)
    if min(band.shape[:2]) < 6:
        return False
    mask = band.min(2)-3*np.ptp(band,axis=2)>105
    cols = np.flatnonzero(mask.any(0))
    runs = np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
    if len(runs)!=2:
        return False
    one,mark = (mask[:,run] for run in runs)
    rows = np.flatnonzero(one.any(1))
    cross = np.flatnonzero(mark.any(1))
    height = len(rows)
    if not (.09*h<=height<=.17*h and .5*height<=len(cross)<=height
            and abs(cross[-1]-rows[-1])<=height*.22
            and .4*height<=mark.shape[1]<=height and cols[-1]>=mask.shape[1]-w*.12):
        return False
    stem = one[rows[round(height*.35):round(height*.86)]]
    return (one.shape[1]<=height*.68 and stem.sum(0).max()==len(stem)
            and stem.sum(1).max()<=max(2,height*.27))


def gift_grams(tile, unit):
    # Read the three gram digits separately from the tiny Cyrillic unit.
    # A full kg label or partial number must never match a gram label.
    h = len(tile)
    band = tile[h-round(unit*.27):h-round(unit*.045),round(unit*.035):round(unit*.68)]
    if min(band.shape[:2]) < 7:
        return
    a = band.astype(np.int16)
    ink = a.min(2) - 2*np.ptp(a,axis=2)
    for cutoff in (134, 158, 110):
        mask = ink > cutoff
        cols = np.flatnonzero(mask.any(0))
        runs = np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
        if len(runs)!=4:
            continue
        boxes = []
        for run in runs:
            rows = np.flatnonzero(mask[:,run].any(1))
            boxes.append((run[0],rows[0],len(run),rows[-1]-rows[0]+1))
        x,y,w,height = boxes[0]
        if not .085*unit <= height <= .17*unit or x>.14*unit:
            continue
        if not all(abs(t-y)<=height*.23 and abs(b-height)<=height*.23 and
                   .42*height<=width<=1.12*height for _,t,width,b in boxes[:3]):
            continue
        if not .34*height <= boxes[3][3] <= height or boxes[3][2] > height*.85:
            continue
        glyphs = [cv.resize(np.clip(ink[t:t+b,l:l+width],0,255).astype('uint8'),
                            (8,11),interpolation=cv.INTER_LINEAR) for l,t,width,b in boxes[:3]]
        def score(pic, digit):
            ref = np.zeros((11,8),np.uint8)
            cv.polylines(ref,[np.array(MAIL_STROKES[digit],np.int32)],False,255,1)
            return cv.matchTemplate(cv.GaussianBlur(pic,(3,3),.65),
                                    cv.GaussianBlur(ref,(3,3),.65),cv.TM_CCOEFF_NORMED)[0,0]
        if min(score(pic,'0') for pic in glyphs[1:]) < .52:
            continue
        scores = sorted(((score(glyphs[0],d),d) for d in '2468'),reverse=True)
        if scores[0][0]>.58 and scores[0][0]-scores[1][0]>.09:
            return int(scores[0][1])//2


def gift_quantity(tile, api, digits, tall=False, counter=None):
    h, w = tile.shape[:2]
    # The weight label has the same font on one- and two-slot cards.
    unit = min(h, w*76/74)
    if tall:
        unit = w*76/148
    grams_qty = gift_grams(tile,unit)
    if grams_qty:
        return grams_qty
    strip = tile[h-round(unit*.23):h-round(unit*.04),round(unit*.035):round(unit*.70)]
    if min(strip.shape[:2]) < 5:
        return
    a = strip.astype(np.int16)
    ink = a.min(2) - np.ptp(a,axis=2)*3
    clean = np.repeat(np.clip((ink-86)*1.8+30,20,255).astype('uint8')[:,:,None],3,axis=2)
    for pic in (clean, strip):
        text = read(api, pic).lower().replace(' ', '')
        match = re.fullmatch(r'([2468]00)г|([0-9]{1,4})(?:[,.]([2468]))?кг', text)
        if not match:
            continue
        grams, kg, fraction = match.groups()
        # Require a second independent reading of the numeric part.
        check = read(digits, pic)
        if check != (grams or kg+(fraction or '')):
            continue
        if kg and not fraction:
            # Whole kg may be an OCR decimal loss. Cross-check the top
            # digits independently, even when the trailing x was clipped.
            expected = str(int(kg)*5)
            if counter and expected == '1'+str(counter):
                return int(expected)
            if counter == int(expected):
                return counter
            corner = tight_counter(tile)
            if corner is None:
                continue
            for mode in (PSM.SINGLE_WORD, PSM.SINGLE_LINE):
                raw = read(digits,corner,mode).lower().strip().rstrip('x')
                if raw == expected:
                    return int(expected)
            # If only a suffix survived, require the full glyph count.
            if counter and expected.endswith(str(counter)):
                ink = corner.min(2)>130
                cols = np.flatnonzero(ink.any(0))
                runs = np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
                if len(runs)==len(expected)+1 and all(
                        ink[:,run].any(1).sum() >= .5*len(ink) for run in runs):
                    return int(expected)
            continue
        if grams:
            return int(grams)//200
        return int(kg)*5 + int(fraction or 0)//2 or None


def compact_mail_number(band):
    # On a downscaled attachment adjacent strokes may share a column.
    # Locate the two arms of the x and use the taller digit band to its right.
    mask = band.min(2) > 100
    rows,cols = np.where(mask)
    if not len(rows):
        return
    top,bottom = int(rows.min()),int(rows.max()+1)
    height = bottom-top
    if height < 7:
        return
    upper = np.flatnonzero(mask[top:top+max(1,height//4)].any(0))
    if not len(upper):
        return
    start = int(upper[0])
    if not .55*height <= start-cols.min() <= 1.18*height:
        return
    width = int(cols.max()+1-start)
    n = round(width/(height*.81))
    if not 1<=n<=7 or not .66<=width/(n*height)<=.91:
        return
    # Compare individual contours only for the distinctive double-loop and
    # diagonal forms. Leave other characters to the general OCR engine.
    result = ''
    for i in range(n):
        l = start+round(width*i/n)
        r = start+round(width*(i+1)/n)
        patch = band[top:bottom,l:r].min(2)
        gray = cv.resize(patch,(8,11),interpolation=cv.INTER_LINEAR)
        scores = []
        for digit,points in MAIL_STROKES.items():
            ref = np.zeros((11,8),np.uint8)
            cv.polylines(ref,[np.array(points,np.int32)],False,255,1)
            smooth = lambda a: cv.GaussianBlur(a,(3,3),.65).astype(np.float32)
            scores.append((cv.matchTemplate(smooth(gray),smooth(ref),cv.TM_CCOEFF_NORMED)[0,0],digit))
        scores.sort(reverse=True)
        if scores[0][0]<.86 or scores[0][0]-scores[1][0]<.065:
            return
        result += scores[0][1]
    return int(result) if not result.startswith('0') else None


MAIL_STROKES = {
    '1': [(1,3),(4,0),(4,10)],
    '4': [(6,10),(6,0),(0,7),(7,7)],
    '7': [(0,0),(7,0),(2,10)],
    '2': [(0,1),(1,0),(6,0),(7,1),(7,3),(1,6),(0,7),(0,10),(7,10)],
    '8': [(1,5),(0,4),(0,1),(1,0),(6,0),(7,1),(7,4),(6,5),(1,5),
          (0,6),(0,9),(1,10),(6,10),(7,9),(7,6),(6,5)],
    '3': [(0,1),(1,0),(6,0),(7,1),(7,4),(6,5),(2,5),(6,5),(7,6),(7,9),(6,10),(1,10),(0,9)],
    '0': [(0,1),(1,0),(6,0),(7,1),(7,9),(6,10),(1,10),(0,9),(0,1)],
    '6': [(7,1),(6,0),(1,0),(0,1),(0,9),(1,10),(6,10),(7,9),(7,6),(6,5),(0,5)],
    '9': [(0,9),(1,10),(6,10),(7,9),(7,1),(6,0),(1,0),(0,1),(0,4),(1,5),(7,5)],
    '5': [(7,0),(0,0),(0,5),(6,5),(7,6),(7,9),(6,10),(1,10),(0,9)],
}


def mail_digits(band, mask, digits, stems_only=False):
    # The leading x is shorter than the digits and shares their baseline.
    # Split the runs before OCR so x and the first digit cannot become one x.
    columns = np.flatnonzero(mask.any(axis=0))
    runs = np.split(columns, np.flatnonzero(np.diff(columns)>1)+1)
    if not 2 <= len(runs) <= 8:
        return
    bounds = []
    for run in runs:
        rows = np.flatnonzero(mask[:,run].any(axis=1))
        bounds.append((rows[0],rows[-1]+1))
    top = min(t for t,b in bounds[1:])
    bottom = max(b for t,b in bounds[1:])
    height = bottom-top
    if height < 5 or not .42*height <= bounds[0][1]-bounds[0][0] <= .95*height:
        return
    if any(abs(b-bottom)>max(1,height*.18) for t,b in bounds):
        return
    if any(b-t < height*.75 for t,b in bounds[1:]):
        return
    left,right = runs[1][0],runs[-1][-1]+1
    count = len(runs)-1
    # Tesseract often reads the angled tip of a thin 1 as a 4.
    ones = []
    fours = []
    for run in runs[1:]:
        body = mask[top+height//3:bottom,run]
        bar = body[len(body)//3:2*len(body)//3+1]
        fours.append(.62*height <= len(run) <= height and
                     bar.sum(1).max() >= len(run)*.86 and
                     body[:,len(run)//2:].sum(0).max() >= .85*len(body) and
                     body[-1].sum() <= max(2,height*.3))
        ones.append(len(run) <= height*.61 and
                    body.sum(0).max() >= .8*len(body) and
                    body.sum(1).max() <= max(2, height*.28))
    if any(ones) and all(a or b for a,b in zip(ones,fours)):
        return int(''.join('1' if one else '4' for one in ones))
    if stems_only:
        return
    crop = band[max(0,top-1):bottom+1,left-1:right+1]
    digits.SetVariable('tessedit_char_whitelist','0123456789')
    try:
        for pic in (crop, np.where(crop>130,235,32).astype('uint8')):
            text = read(digits,pic,PSM.SINGLE_WORD).strip()
            if text.isdecimal() and len(text)==count and int(text):
                return int(''.join('1' if one and digit=='4' else digit
                                   for digit,one in zip(text,ones)))
    finally:
        digits.SetVariable('tessedit_char_whitelist','0123456789xX')


@lru_cache(maxsize=1)
def mail_templates():
    templates = {}
    for digit,points in MAIL_STROKES.items():
        glyph = np.zeros((13,10),np.uint8)
        cv.polylines(glyph,[np.array(points,np.int32)+1],False,255,1)
        templates[digit] = cv.GaussianBlur(glyph,(3,3),.75)
    return templates


def scaled_mail_number(tile):
    # Bring the attachment back to a common scale. Search each glyph within
    # a small offset because adjacent strokes merge at fractional scales.
    band = cv.resize(tile,(74,76),interpolation=cv.INTER_CUBIC)[54:71,5:71]
    ink = band.min(2)
    mask = (ink>106)&(np.ptp(band,axis=2)<48)
    rows,cols = np.where(mask)
    if len(cols)<11 or cols.max()<56 or not 8<=np.ptp(rows)<=12:
        return
    columns = np.unique(cols)
    gaps = np.flatnonzero(np.diff(columns)>3)
    start = int(columns[gaps[-1]+1]) if len(gaps) else int(columns[0])
    right = int(columns[-1])+1
    n = round((right-start-7)/9)
    if not 1<=n<=6 or abs(right-start-7-9*n)>2:
        return
    # Require the short x prefix, not just numbers or a bright badge.
    prefix = np.flatnonzero(mask[:,start:start+6].any(1))
    if not len(prefix) or prefix.min()<rows.min()+1 or prefix.max()<rows.max()-2:
        return
    target = cv.GaussianBlur(ink,(3,3),.6)
    result = ''
    for i in range(n):
        edge = right-9*(n-i)
        patch = target[:,edge-2:edge+12]
        scores = sorted(((cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED).max(),d)
                         for d,ref in mail_templates().items()), reverse=True)
        if scores[0][0]<.62 or scores[0][0]-scores[1][0]<.06:
            return
        result += scores[0][1]
    if not result.startswith('0'):
        return int(result)


def mail_count(tile, digits):
    h,w = tile.shape[:2]
    if not .82 < w/h < 1.14:
        return
    band = tile[round(h*.70):round(h*.96),round(w*.06):round(w*.97)]
    light = band.min(2)
    mask = (light > 148) & (np.ptp(band,axis=2)<42)
    soft = (light > 95) & (np.ptp(band,axis=2)<42)
    if soft[:,-round(w*.18):].any():
        narrow = mail_digits(band,soft,digits,stems_only=True)
        if narrow:
            return narrow
    if mask.sum()<12 or not mask[:,-round(w*.18):].any():
        return
    rows,cols = np.where(mask)
    if np.ptp(rows)<h*.06:
        return
    compact = scaled_mail_number(tile) or compact_mail_number(band)
    if compact:
        return compact
    split = mail_digits(band,mask,digits)
    if split:
        return split
    for limit in (115, 145, 85):
        ink = np.clip((light.astype(float)-limit)*2+70,0,255).astype('uint8')
        pic = ink[max(0,rows.min()-1):rows.max()+2,max(0,cols.min()-1):cols.max()+2]
        pic = np.repeat(pic[:,:,None],3,axis=2)
        for mode in (PSM.SINGLE_LINE, PSM.SINGLE_WORD):
            text = read(digits,pic,mode).replace(' ','').lower()
            if re.fullmatch(r'x[1-9][0-9]{0,6}',text):
                return int(text[1:])


def attachment_row(im, regions, digits):
    # A full mailbox screenshot can also contain avatars, buttons and
    # square panels. Only scan adjacent attachments with a blank top edge.
    candidates = []
    for x,y,w,h in regions:
        if not .82<w/h<1.14 or w>256:
            continue
        tile = im[y:y+h,x:x+w]
        if np.count_nonzero(tile[round(h*.05):round(h*.2),w//2:-3].min(2)>128)>5:
            continue
        candidates.append((x,y,w,h))
    if len(candidates)>100:
        return {}
    # Keep unrelated rows (e.g. navigation icons) out of the vote.
    rows = []
    for box in sorted(candidates,key=lambda b:(b[1],b[0])):
        x,y,w,h = box
        for row in rows:
            _,top,width,height = row[0]
            if abs(y-top)<.08*h and abs(h-height)<.08*h and abs(w-width)<.08*w:
                row.append(box)
                break
        else:
            rows.append([box])
    mail = {}
    for row in rows:
        row.sort()
        if len(row)!=len(regions) and not any(
                .98*b[2]<=a[0]-b[0]<=1.17*b[2] for b,a in zip(row,row[1:])):
            continue
        readings = {(x,y,w,h):mail_count(im[y:y+h,x:x+w],digits) for x,y,w,h in row}
        if sum(bool(q) for q in readings.values())>=max(1,len(row)*.5):
            mail.update(readings)
    return mail


def mail_gift(tile):
    # Small centred mail icons have a different scale from inventory artwork.
    a = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA).astype(float)
    r,g,b = a[10:56,9:65].transpose(2,0,1)
    warm = (r>b+14)&(r>64)
    teal = (b>r+7)&(g>r+6)&(g>52)
    if ((r>g*1.65)&(r>62)&(b<70)).sum()>170 and warm[:16].sum()>20:
        return 'Огромный подарок'
    if (warm & (r>138)&(g>110)).sum()>90 and warm[:18].sum()>40:
        return 'Скромный подарок'
    if teal.sum()>100 and teal[:16].sum()<20 and teal[40:].sum()<45:
        return 'Обычный подарок'
    if warm.sum()>135 and warm[:16].sum()<20 and warm[40:].sum()<45:
        return 'Маленький подарок'
    if ((g>60)&(abs(r-b)<28)).sum()>240 and ((g>r+5)&(g>b-3)).sum()>45:
        return 'Большой подарок'


def retry_card_title(tile, api, catalog):
    """Retry the title when the card crop includes space above its border."""
    h, w = tile.shape[:2]
    neutral = tile[:round(h*.56), 3:w-3].min(axis=2)
    if not neutral.size:
        return ''
    # A title is a short run of rows containing pale, neutral text.
    counts = (neutral > 155).sum(axis=1)
    rows = np.flatnonzero((counts >= max(4,w*.045)) & (counts < w*.65))
    for run in np.split(rows,np.flatnonzero(np.diff(rows)>2)+1):
        if not len(run) or not .03*h <= run[-1]-run[0]+1 <= .14*h:
            continue
        band = neutral[max(0,run[0]-3):run[-1]+4]
        clean = np.clip((band.astype(np.int16)-110)*3,0,255).astype(np.uint8)
        text = read(api,np.repeat(clean[:,:,None],3,axis=2))
        key = norm(COUNT.sub('',text))
        if len(key)>=6 and key in catalog:
            return catalog[key]
    return ''


def side_panel(im, box, boxes):
    x, y, w, h = box
    if w > h*.62 or x > 3 or len(boxes)<2:
        return False
    # A sidebar has flat vertical bands with text confined to the far left.
    region = im[y+4:y+h-4, x+3:x+w-3].astype(np.int16)
    if not region.size:
        return False
    variation = np.max(np.abs(region-np.median(region,axis=0)),axis=2)
    return (np.mean(variation < 12) > .87 and
            np.mean(variation[:,region.shape[1]//2:] > 24) < .008)


def recover_wide_cards(im, boxes, regions):
    """Use closed borders to recover a missing or vertically clipped wide slot."""
    for x,y,w,h in regions:
        if not 1.83 < w/h < 2.08 or w < 60:
            continue
        tile = im[y:y+h,x:x+w]
        if (tile[-3:].min(2)>102).mean(1).max() < .8 or tight_counter(tile) is None:
            continue
        if np.count_nonzero(tile[-h//4:,:w//3].min(2)>145) < 10:
            continue
        # Keep intact grid crops, including their original sample alignment.
        same = [(a,b,c,d) for a,b,c,d in boxes
                if abs(a-x)<w*.06 and abs(c-w)<w*.1 and y <= b+d*.2 < y+h]
        if any(abs(b-y)<4 and abs(d-h)<5 for a,b,c,d in same):
            continue
        if any(a < x+w*.5 < a+c and b <= y+h*.5 < b+d
               for a,b,c,d in boxes if (a,b,c,d) not in same):
            continue
        if any(b+d > y+h+5 for a,b,c,d in same):
            continue  # split_wide_cards handles stacked cards
        boxes = [box for box in boxes if box not in same] + [(x,y,w,h)]
    return boxes


def split_wide_cards(im, box):
    x,y,w,h = box
    if not .48*w <= h <= 1.4*w:
        return [box]
    slot = round(w*76/148)
    gray = cv.cvtColor(im[y:y+h,x+4:x+w-4], cv.COLOR_RGB2GRAY)
    # A long pale quality rule marks the bottom of each wide card.
    bright = np.flatnonzero((gray>87).mean(axis=1)>.82)
    # The same rule can cover two or three pixels after resampling.
    rules = [run[-1] for run in np.split(bright,np.flatnonzero(np.diff(bright)>1)+1)
             if 1<=len(run)<=max(2,round(slot*.035))]
    # A wide item may sit above two independent cells. The initial crop
    # sometimes starts halfway down the artwork, so anchor on the bottom rule.
    for rule in rules:
        end = int(rule)+1
        top = y+end-slot
        if not (w >= 56 and slot*.25 <= end <= slot*1.35 and top >= 0 and h-end >= slot*.92):
            continue
        bottom = min(y+h,y+end+slot)
        lower = im[y+end:bottom,x:x+w]
        borders = rule_mask(cv.cvtColor(lower,cv.COLOR_RGB2GRAY))
        mid = w//2
        if borders[3:-3,mid-3:mid+4].mean(0).max() < .6:
            continue
        upper = im[top:y+end,x:x+w]
        if tight_counter(upper) is None:
            continue
        cells = []
        for left,right in ((0,mid),(mid,w)):
            cell = lower[:,left:right]
            # A faint central lock can pass the contrast test on a flat crop.
            inside = cell[3:-3,3:-3]
            if inside.max() < 115 and np.ptp(inside,axis=2).max() < 15:
                continue
            if occupied(cell):
                cells.append((x+left,y+end,right-left,len(cell)))
        if cells:
            return [(x,top,w,slot),*cells]
    ends = [int(r)+1 for r in rules if slot*.94 <= r+1 <= slot*1.35]
    if not ends:
        return [box]
    end = ends[-1]
    start = max(0,end-slot)
    first = (x,y+start,w,end-start)
    tail = im[y+end:y+h,x:x+w]
    if len(tail) >= slot*.4 and (not occupied(tail) or
            (tail[3:-3,3:-3].max()<115 and np.ptp(tail[3:-3,3:-3],axis=2).max()<15)):
        return [first]
    if h-end < slot*.87:
        return [first] if h-end < slot*.48 else [box]
    second = im[y+end:y+min(h,end+slot),x:x+w]
    corner = second[:round(slot*.26),-round(w*.32):]
    if np.count_nonzero(corner.min(axis=2)>145)<10 or not occupied(second):
        return [box]
    return [first,(x,y+end,w,len(second))]


def inventory_toolbar(im, box, boxes):
    """Match a flat text bar above the inventory, including split tabs."""
    x, y, w, h = box
    if w < 3.5*h or y > h:
        return False
    below = any(y+h-3 <= top <= y+h+1.1*h and height >= 1.4*h
                and left < x+w and left+width > x
                for left,top,width,height in boxes)
    if not below:
        return False
    inner = im[y+3:y+h-3, x+3:x+w-3].astype(np.int16)
    background = np.median(inner,axis=1,keepdims=True)
    flat = np.max(np.abs(inner-background),axis=2) < 12
    return flat.mean() > .80 and np.mean(np.ptp(inner,axis=2)>20) < .02


def restore_header(im, box, boxes):
    # A thin rule between category and title can be mistaken for a slot edge.
    x, y, w, h = box
    if not .77*w <= h <= .94*w or w < 75:
        return box
    top = max(0, y+h-round(w*152/148))
    if not .10*w <= y-top <= .23*w:
        return box
    if any(left < x+w and left+width > x and start+height > top+2 and start < y
           for left,start,width,height in boxes):
        return box
    header = im[top+2:y-1,x:x+w].min(axis=2)
    if header.size and np.count_nonzero(header[:,-w//3:]>150)>=10 and (
            np.count_nonzero(header[:,:w//3]>150)>=10 or
            tight_counter(im[top:y+h,x:x+w]) is not None):
        return x, top, w, h+y-top
    return box


_engines = local()


@contextmanager
def ocr_engines():
    # Keep both language models on their owning thread, never across workers.
    if not hasattr(_engines, 'pair'):
        data = str(ROOT/'tessdata')
        _engines.pair = (PyTessBaseAPI(path=data,lang='rus+eng'),
                         PyTessBaseAPI(path=data,lang='eng'))
    try:
        yield _engines.pair
    finally:
        for engine in _engines.pair:
            engine.Clear()
            engine.ClearAdaptiveClassifier()


@lru_cache(maxsize=2)
def name_index(prices):
    catalog = {norm(n):n for n in NAMES + list(prices) if norm(n)}
    # Limit fuzzy comparisons to strings of comparable length.
    by_length = {}
    for key in catalog:
        by_length.setdefault(len(key), []).append(key)
    return catalog, by_length


def reading_order(boxes):
    """Keep row order stable when neighbouring borders round differently."""
    ordered = []
    top = None
    for box in sorted(boxes,key=lambda b:b[1]):
        if top is None or box[1]-top>max(4,round(min(box[2:])*.08)):
            top = box[1]
        ordered.append((top,box[0],box))
    return [box for _,_,box in sorted(ordered)]


def scan(image, prices, samples, single=False, grid=None):
    im = np.asarray(image if image.mode=='RGB' else image.convert('RGB'))
    if min(im.shape[:2]) < 14:
        return []
    catalog, by_length = name_index(tuple(prices))
    regions = None
    panels = [] if single or grid else list(inventory_panels(im,cv.cvtColor(im,cv.COLOR_RGB2GRAY)))
    units = {box:unit for panel,unit in panels for box in panel}
    if panels:
        boxes = reading_order(units)
        if not boxes:
            return []
    elif single:
        boxes = []
    elif grid:
        boxes = grid_boxes(im, grid)
        if not boxes:
            return []
    else:
        boxes = grid_boxes(im)
        if boxes is None:
            regions = cards(im)
            boxes = find_saved(im, samples, regions.copy())
    if not boxes:
        boxes = [(0, 0, image.width, image.height)]
    result = []
    with ocr_engines() as (api,digits):
        digits.SetVariable('tessedit_char_whitelist', '0123456789xX')
        mail = {}
        hints = {}
        if not grid and not single and not panels:
            if regions is None:
                regions = cards(im)
            mail = attachment_row(im,regions,digits)
            if mail:
                boxes = list(mail)
        if not panels and not mail and len(boxes)==1:
            x,y,w,h = boxes[0]
            q = mail_count(im[y:y+h,x:x+w],digits)
            if q:
                mail[boxes[0]] = q
        if mail:
            hints = {(x,y,w,h):mail_gift(im[y:y+h,x:x+w]) for x,y,w,h in boxes}
        gift_set = len(set(hints.values())-{None}) >= 3
        if not (single or grid or mail or panels):
            boxes = [box for box in boxes if not inventory_toolbar(im, box, boxes)]
            boxes = [box for box in boxes if not side_panel(im, box, boxes)]
            boxes = [restore_header(im, box, boxes) for box in boxes]
            boxes = [part for box in boxes for part in split_wide_cards(im, box)]
            boxes = recover_wide_cards(im, boxes, regions)
            boxes = reading_order(boxes)
        for x, y, w, h in boxes:
            tile = im[y:y+h, x:x+w]
            if (not single and not occupied(tile)) or (single and locked_empty(tile)):
                continue
            candidates = ()
            checked = None
            name = similar(tile, samples) or aligned_sample(tile, samples)
            if not name and not mail and x+w >= im.shape[1]-2 and .80 < w/h < .95:
                # The selection may cut off the right edge of a one-slot card.
                # Compare the same visible area of the saved artwork.
                clipped = []
                for label, aspect, _, original in samples:
                    if norm(label) == 'скромныйподарок' and .94 < aspect < 1.04:
                        part = original[:, :round(original.shape[0]*w/h)]
                        clipped.append((label, w/h, signature(part), part))
                if similar(tile, clipped) and gift_quantity(tile, api, digits):
                    name = clipped[0][0]
            method = 'Мой образец'
            box = (x,y,w,h)
            unit = units.get(box, min(h,w*76/74))
            if not mail and not panels and w>=90 and .88<w/h<1.08:
                # A separately selected two-slot title card has a category divider.
                rule = tile[round(h*.135):round(h*.18),w//12:-w//12]
                if (rule.min(2)>90).mean(1).max()>.8:
                    unit = h/2
            if mail:
                # The upper corner of an attachment is artwork, not a second counter.
                qty,durability = mail.get(box),False
            else:
                qty,durability = inventory_quantity(tile,digits,unit,bool(panels))
            hint = hints.get(box)
            if mail and hint and name and norm(name) in GIFT_NAMES and norm(name)!=norm(hint):
                # Similar dark backgrounds alone must not transfer a different gift's price.
                if not any(n == name and np.mean(np.abs(signature(tile)-saved)) < 3
                           for n,_,saved,_ in samples):
                    name = ''
            if hint and not name and gift_set:
                name, method = catalog[norm(hint)], 'Почта · вид подарка'
            titled = h>unit*1.65 and w>unit*1.5
            icon = None
            if panels and not titled and not name and qty:
                # A single slot has no title. Avoid OCR of artwork and weight
                # when the catalogue has a unique, high-confidence match.
                icon = identify_icon(tile)
                if icon[0] and norm(icon[0]) not in GIFT_NAMES:
                    name,method = icon[0], 'Иконка'
            if not name or not qty:
                lines = read(api, tile, PSM.SPARSE_TEXT).splitlines()
                if not mail:
                    qty = qty or number(' '.join(lines))
                if not name and (h >= 90 or h>unit*1.65):
                    # Lift neutral title text off the item artwork beneath it.
                    band = tile[round(h*.165):round(h*.31)]
                    light = band.min(axis=2).astype(np.int16)
                    cutoff = 75 if titled and unit<60 else 145
                    title = np.clip((light-cutoff)*3+110,0,255).astype(np.uint8)
                    lines.insert(0,read(api,np.repeat(title[:,:,None],3,axis=2)))
                    if norm(lines[0]) not in catalog:
                        lines.append(read(api, tile[round(h*.15):round(h*.32)]))
                words = [norm(COUNT.sub('', line)) for line in lines]
                if not name:
                    name = next((catalog[s] for s in words if len(s)>=3 and s in catalog), '')
                    method = 'Название'
                if not name and not mail and (h >= 90 or h>unit*1.65):
                    name = retry_card_title(tile, api, catalog)
                if not mail and not durability and not name and qty and (1.75 < w/h < 2.15 or .85 < w/h < 1.1):
                    # A colour match alone is insufficient to assign a saved price.
                    centre = tile[h//4:3*h//4,w//4:3*w//4].astype(float)
                    red,green,blue = centre.transpose(2,0,1)
                    gift = None
                    if w < 1.1*h:
                        # Pale folded paper above the darker tan body of a bag.
                        paper = (red>145)&(green>115)&(red>blue+15)
                        tan = (red>green+6)&(green>blue+6)&(red>85)
                        if paper[:h//5].mean()>.15 and tan.mean()>.35:
                            gift = 'скромныйподарок'
                    elif ((red>green+10)&(green>blue+8)).mean()>.40:
                        gift = 'маленькийподарок'
                    elif ((blue>red+12)&(green>red+9)).mean()>.35:
                        gift = 'обычныйподарок'
                    if gift:
                        checked = gift_quantity(tile,api,digits,counter=qty)
                    if gift and checked==qty:
                        name, method, candidates = catalog[gift], 'Цвет и вес подарка', ()
                if not name:
                    name,candidates = icon or identify_icon(tile,titled,bool(mail))
                    if norm(name) == 'огромныйподарок' and hint != name and mail:
                        candidates, name = (name,), ''
                    if hint and not name:
                        candidates = tuple(dict.fromkeys((hint,)+candidates))
                    method = 'Иконка' if name else 'Неизвестный предмет'
                if not name and titled and candidates:
                    # Icons can be shared by unrelated names. A truncated
                    # title can disambiguate them only when its prefix agrees
                    # with exactly one catalogue entry, including custom names.
                    for word in words:
                        if len(word)<8:
                            continue
                        matches = [key for key in catalog if key.startswith(word)]
                        if len(matches)==1 and catalog[matches[0]] in candidates:
                            name,method,candidates = catalog[matches[0]], 'Название и иконка', ()
                            break
                if not name:
                    for word in words:
                        if len(word) < 6:
                            continue
                        pool = (key for size in range(len(word)-2,len(word)+3)
                                for key in by_length.get(size,()))
                        closest = difflib.get_close_matches(word, pool, n=2, cutoff=.86)
                        if len(closest)==1 and (not candidates or catalog[closest[0]] in candidates):
                            name = catalog[closest[0]]
                            method = 'Похожее название'
                            candidates = ()
                            break
            if method == 'Иконка' and norm(name) == 'огромныйподарок':
                r,g,b = tile.astype(float).transpose(2,0,1)
                if ((r>g*1.6)&(r>b*1.45)&(r>55)).mean() < .045:
                    candidates, name, method = (name,), '', 'Проверь подарок'
            if not mail and not durability and norm(name) in GIFT_NAMES:
                checked = checked or gift_quantity(tile, api, digits, norm(name) in {'большойподарок', 'огромныйподарок'}, counter=qty)
                if not checked and qty in (None,4) and norm(name)=='скромныйподарок' and single_gift_counter(tile):
                    qty = 1
                    method += ' · По форме цифры'
                if checked and checked != qty:
                    qty = checked
                    method += ' · По весу'
            if durability:
                method += ' · Прочность'
            result.append(Stack(Image.fromarray(tile), name, qty, method, (x,y,w,h), candidates))
    return result
