from bisect import bisect_left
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
from PIL import Image, ImageOps, ImageDraw
from tesserocr import PyTessBaseAPI, PSM

ROOT = Path(__file__).resolve().parent
ITEMS = json.loads((ROOT / 'items.json').read_text('utf8'))
ITEMS.update(gift1='Огромный подарок', gift2='Большой подарок')
NAMES = sorted(set(ITEMS.values()))
COUNT = re.compile(r'(?<![\w.,-])(\d{1,7})\s*[xх×ХX](?!\w)|(?<!\w)[xх×ХX]\s*(\d{1,7})\b')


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


def join_slots(im,vertical,horizontal,xs,ys,dx,dy,require_wide=False,soft=False):
    slots = {(i,j) for i in range(len(xs)-1) for j in range(len(ys)-1)
             if xs[i+1]-xs[i]>.66*dx and ys[j+1]-ys[j]>.66*dy}

    def separated(mask,at,start,end):
        segment = mask[start+4:end-4,max(0,at-2):at+3]
        if soft:
            # Speckled artwork can occupy a five-pixel band without forming
            # one straight divider. Require support along a common line.
            return segment.any(axis=1).mean()>.56 and segment.mean(axis=0).max()>.40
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


def grid_peaks(profile, threshold):
    """Collapse adjacent responses from one wide or antialiased divider."""
    pts = np.flatnonzero(profile>threshold)
    return [int(run[profile[run].argmax()]) for run in
            np.split(pts,np.flatnonzero(np.diff(pts)>8)+1) if run.size]


def fitted_rows(gray, support, anchors, dy, strong_columns):
    """Score row boundaries against the pitch implied by the columns."""
    h = len(gray)
    for anchor in [*anchors,h]:
        line = anchor + int(anchor<h and gray[anchor].mean()>70)
        top = line-round(round(line/dy)*dy)
        if not -.14*dy<=top<=.42*dy:
            continue
        ys = [max(0,top)]
        hits = 0
        score = 0
        for j in range(1,round((h-top)/dy)+1):
            y = top+round(j*dy)
            if y>h+.12*dy:
                break
            lo = y-4
            nearby = support[lo:y+5]
            if len(nearby):
                offset = abs(np.arange(len(nearby))-4)
                pos = lo+int((nearby-offset*.01).argmax())
            else:
                pos = h
            if pos<h and support[pos]>.21:
                hits += 1
                score += support[pos] - abs(pos-y)/100
                y = pos + int(gray[pos].mean()>70)
            elif abs(y-h)<=max(3,.035*dy) and (anchor<h or abs(top)<=3):
                # An edge can complete a partial observation, but cannot
                # supply the pitch on its own.
                hits += 1
                score += .58
                y = h
            ys.append(min(y,h))
        if len(ys)==2 and h-ys[-1]<.35*dy:
            # A strip with one visible row has only one lower border.
            if score<.58 or not strong_columns:
                continue
        elif hits<.65*(len(ys)-1) or score<.78 or len(ys)<3:
            continue
        yield score,ys


def column_fits(vx,xx,height,strict):
    """Propose pitches without skipping a strong internal separator."""
    w = len(vx)
    peaks = [x for x in xx if vx[x]>.9] if strict else xx
    if len(peaks)<2:
        return
    for cols in range(3,13):
        # A tight selection often omits one or both outer strokes.
        left = peaks[0] if peaks[0]<.56*w/cols else 0
        right = peaks[-1] if w-peaks[-1]<.56*w/cols else w
        dx = (right-left)/cols
        origin = left
        if strict and len(peaks)>=3 and (left==0)!=(right==w):
            # Missing interior rules are common on multi-slot items. Estimate
            # pitch between the outer visible strokes, then clip only the
            # extrapolated edge. A clipped edge must not shift every column.
            pitch = (peaks[-1]-peaks[0])/(cols-1)
            gap = w-peaks[-1] if right==w else peaks[0]
            if (.8*pitch<gap<=pitch or
                    (len(peaks)==cols and abs(gap-pitch)<.06*pitch)):
                dx = pitch
                origin = peaks[0] if right==w else peaks[0]-pitch
        dy = dx*76/74
        single_row = .9*dy<height<1.35*dy
        if not 35<=dx<=300:
            continue
        # With just two solid strokes only accept a complete strip of
        # equally spaced interior dividers between the two cropped edges.
        if strict and len(peaks)==2 and not (single_row and len(peaks)==cols-1 and
                                             left==0 and right==w):
            continue
        xs = np.rint(origin+np.arange(cols+1)*dx).astype(int).clip(0,w)
        fit = [x for x in peaks if min(abs(xs-x))<=3]
        edges = len(fit) + int(left!=peaks[0]) + int(right!=peaks[-1])
        if (len(fit)<2 or edges<max(3,cols*.48) or vx[fit].sum()<vx[peaks].sum()*.60
                or any(vx[x]>.73 and x not in fit for x in peaks)):
            continue
        if strict and any(vx[x]>.73 and min(abs(xs-x))>.15*dx for x in xx):
            continue
        for x in fit:
            j = int(np.argmin(abs(xs-x)))
            if abs(xs[j]-x)>1:
                xs[j] = x
        strong = edges>=cols/2+1 and min(vx[fit])>=.42
        yield xs.tolist(),dx,dy,strong,vx[fit].sum()-.08*cols


def above_locks(im,gray,box,upper):
    """Shorten a merged card only if the remaining space contains locks."""
    x,y,width,height = box
    if upper==box and width<140 and .88<width/height<1.08:
        # At low DPI the bottom rule loses brightness. Measure its
        # contrast against the neighbouring rows before testing locks.
        mid = y+round(width*76/148)
        band = gray[mid-4:mid+4,x+4:x+width-4].astype(np.int16)
        if len(band)==8:
            light = 2*band[1:-1]-band[0]-band[-1]
            response = (light>40).mean(1)
            if response.max()>.82:
                upper = (x,y,width,mid-2+int(response.argmax())-y)
    tail = im[upper[1]+upper[3]:y+height,x:x+width]
    if upper!=box and (locked_empty(tail) or
            all(locked_empty(cell) for cell in np.array_split(tail,2,axis=1))):
        return upper
    return box


def cropped_grid(im, gray):
    """Fit a single selection from both axes, even when every column spans two slots."""
    h,w = gray.shape
    if h < 40 or w < 110 or h > 850 or w > 2100:
        return
    kernel = np.ones((1,7),np.uint8)
    # Both dark rules and light rarity lines separate rows.
    horizontal = (((gray.T<41) & (cv.morphologyEx(gray.T,cv.MORPH_BLACKHAT,kernel)>6)) |
                  ((gray.T>65) & (cv.morphologyEx(gray.T,cv.MORPH_TOPHAT,kernel)>25)))
    # Ignore coloured edges inside a large item. A weak shadow is only
    # evidence of a vertical rule if its neighbours are also neutral.
    neutral = np.ptp(im,axis=2)<19
    dark = (gray<41) & neutral
    contrast = cv.morphologyEx(gray,cv.MORPH_BLACKHAT,kernel)
    surround = cv.erode(neutral.astype(np.uint8),np.ones((1,5),np.uint8))
    vertical = dark & ((contrast>3) | ((contrast>2) & (surround>0)))
    vx,hy = vertical.mean(0),horizontal.mean(0)
    # Bright selection outlines leave a narrow shadow at the edge.
    if gray[:,0].mean()>90:
        vx[:5] = 0
    if gray[:,-1].mean()>90:
        vx[-5:] = 0
    xx = grid_peaks(vx,.32)
    yy = grid_peaks(hy,.23)
    if not 2<=len(xx)<=18 or len(yy)>30:
        return
    best = None
    # A dark inset icon edge can mask a missing outer frame. Retry only
    # after the normal fit fails, using full-height dividers as anchors.
    for strict in (False,True):
        for xs,dx,dy,strong,support in column_fits(vx,xx,h,strict):
            for score,ys in fitted_rows(gray[:,xs[0]:xs[-1]],hy,yy,dy,strong):
                # A large pitch represents a single strip of 2x2 cards.
                # Test the fitted rows, not the margins outside the panel.
                if dx>200 and len(ys)!=2:
                    continue
                quality = score+support
                if best is None or quality>best[0]:
                    best = quality,xs,ys,dx,dy,strong
        if best is not None:
            break
    if best is None:
        return
    _,xs,ys,dx,dy,strong = best
    # Downsampling blends a dark divider with its neighbours.
    vertical = cv.morphologyEx(vertical.astype(np.uint8),cv.MORPH_CLOSE,
                                np.ones((5,1),np.uint8)).astype(bool)
    boxes = join_slots(im,vertical,horizontal,xs,ys,dx,dy,soft=True)
    if dx<70 and (not boxes or any(width>3.5*dx for _,_,width,_ in boxes)):
        # A thin separator can blend into both neighbouring cells. Repair
        # only malformed regions or merged wide cards, at fitted positions
        # with a continuous neutral dark line and some visible contrast.
        span = slice(ys[0]+4,ys[-1]-4)
        for x in xs[1:-1]:
            columns = slice(x-2,x+3)
            stripe = dark[span,columns].mean(0)
            strength = vertical[span,columns].mean(0)
            usable = (stripe>.90)&(strength>.24)
            if usable.any() and all(vertical[start+4:end-4,columns].mean(0).max()>.24
                                    for start,end in zip(ys,ys[1:])):
                pos = x-2+int((strength*usable).argmax())
                vertical[:,pos] |= dark[:,pos]
        boxes = join_slots(im,vertical,horizontal,xs,ys,dx,dy,soft=True)
    if not boxes or len(boxes)<2:
        return
    if all(width<1.5*dx for _,_,width,_ in boxes):
        # A strip of square slots can also be a row of mail attachments.
        # Inventory counts are above the artwork, mail counts are below it.
        counters = 0
        for x,y,width,_ in boxes:
            corner = im[y+2:y+round(.26*dy),x+width//2:x+width-2]
            counters += np.count_nonzero(corner.min(2)>125)>=5
        if not strong or counters<max(2,len(boxes)/2):
            return
        # Two stacked 2x1 cards can have the same outer borders as their
        # 2x2 neighbours. Require an internal rule AND a lower counter
        # before halving the pitch used for all the cards in this grid.
        parts = [split_wide_cards(im,box) for box in boxes]
        if any(len(pair)>1 for pair in parts):
            return reading_order([b for pair in parts for b in pair]),dy/2
        # The lower half of a merged slot may contain two padlocks.
        # split_wide_cards returns just the upper item in that case.
        # Keep the shorter box only with independent evidence of locked
        # space below it. A pale line on a tall item is not sufficient.
        trimmed = [above_locks(im,gray,box,upper) for box,(upper,) in zip(boxes,parts)]
        if trimmed!=boxes:
            return reading_order(trimmed),dy/2
    # A visible title can belong to a tall item clipped at the bottom.
    # Extend only its own columns, never a stack with a complete lower line.
    if .32*dy < h-ys[-1] < .66*dy:
        for i,(x,y,width,height) in enumerate(boxes):
            if y+height==ys[-1]:
                edge = horizontal[x+4:x+width-4,ys[-1]-2:ys[-1]+3]
                if edge.mean(0).max()<=.54:
                    boxes[i] = (x,y,width,h-y)
    return boxes,dy


def paired_locks(gray):
    """Two padlocks under one short card, even after the stripes blur."""
    if not gray.size:
        return False
    for cell in np.array_split(gray,2,axis=1):
        a = cv.resize(cell,(32,32),interpolation=cv.INTER_AREA).astype(float)
        background = np.hstack((a[5:27,3:10],a[5:27,22:29]))
        level = background.mean()
        if (background.std()>12 or a[16:19,14:18].mean()<level+30 or
                a[11:16,13:19].max()<level+18 or a[22:26,12:20].mean()>level+10):
            return False
    return True


def mixed_card_row(gray):
    """Recover a strip of wide items from rarity bars and the locks below."""
    h,w = gray.shape
    if not (60<=h<=420 and w>2*h and w<2400):
        return
    # A bar stops just before each slot edge. Fit the centres of several
    # equal-width bars, never the distance between two dark interior pixels.
    bright = cv.morphologyEx(gray,cv.MORPH_TOPHAT,np.ones((7,1),np.uint8))
    lines = ((bright>17)&(gray>60)).astype(np.uint8)
    lines = cv.morphologyEx(lines,cv.MORPH_OPEN,np.ones((1,max(25,round(h*.55))),np.uint8))
    stats = cv.connectedComponentsWithStats(lines)[2][1:]
    bars = sorted((x+(width-1)/2,y+height,width) for x,y,width,height,_ in stats.tolist()
                  if .63*h<=width<=h and height<=5 and y>.32*h)
    if not 3<=len(bars)<=16:
        return
    row = fit_mixed_bars(gray,bars)
    if row:
        return row
    # Downsampling can fade the ends of a lower-contrast short bar.
    # Extend only existing strong runs, with tall bars anchoring both sides.
    bottom = max(end for _,end,_ in bars)
    if bars[0][1]!=bottom or bars[-1][1]!=bottom:
        return
    restored = []
    for centre,end,width in bars:
        if end<bottom-.25*h:
            left = int(centre-(width-1)/2)
            right = left+width
            band = gray[end-1]
            contrast = bright[end-1]
            while left>0 and band[left-1]>55 and contrast[left-1]>10:
                left -= 1
            while right<w and band[right]>55 and contrast[right]>10:
                right += 1
            centre,width = (left+right-1)/2,right-left
        restored.append((centre,end,width))
    if restored!=bars:
        return fit_mixed_bars(gray,restored,recovered=True)


def fit_mixed_bars(gray,bars,*,recovered=False):
    w = gray.shape[1]
    centres,ends,widths = np.array(bars).T
    pitch = (centres[-1]-centres[0])/(len(bars)-1)
    if (np.max(abs(np.diff(centres)-pitch))>.05*pitch or
            np.any(abs(widths/pitch-.94)>.06)):
        return
    edges = [round(centres[0]+(i-.5)*pitch) for i in range(len(bars)+1)]
    if not (0<=edges[0]<.25*pitch and 0<=w-edges[-1]<.25*pitch):
        return
    step = pitch*38/74
    bottom = round(max(ends))
    top = round(bottom-2*step)
    if not 0<=top<.45*step or abs(bottom-min(ends)-step)>.07*step:
        return
    boxes = []
    for left,right,end in zip(edges,edges[1:],ends):
        end = int(end)
        # A faint extension alone must not turn an empty cell into a card.
        if recovered and gray[top+3:end-3,left+3:right-3].std()<12:
            return
        if end<bottom-.5*step:
            if abs(bottom-end-step)>.07*step or not paired_locks(gray[end:bottom,left:right]):
                return
        elif bottom-end>.06*step:
            return
        boxes.append((left,top,right-left,end-top))
    return boxes,step


def measured_rows(support,start,end,step):
    """Accept one regular sequence of visible rules, anchored at both ends."""
    levels = np.flatnonzero(support>.6)
    levels = levels[(levels>=start-3)&(levels<=end+3)]
    if len(levels)<4:
        return
    rows = []
    for group in np.split(levels,np.flatnonzero(np.diff(levels)>3)+1):
        if len(group)>5 or group[-1]-group[0]>4:
            return
        rows.append(int(group[support[group].argmax()]))
    # Closing with a 15-pixel kernel may extend dividers to the image edge.
    top = 7 if start==0 else 3
    bottom = 7 if end==len(support) else 3
    if len(rows)<4 or abs(rows[0]-start)>top or abs(rows[-1]-end)>bottom:
        return
    pitch = (rows[-1]-rows[0])/(len(rows)-1)
    if .85*step<=pitch<=1.18*step and np.max(abs(np.diff(rows)-pitch))<=2:
        return rows,pitch


def inventory_panels(im, gray):
    """Locate independent inventory grids, including panels inside a larger capture."""
    crop = cropped_grid(im,gray) or mixed_card_row(gray)
    if crop:
        yield crop
        return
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
        boxes = None
        if len(ys)>=3 and sum(support[max(0,y-3):y+4].max()>.42 for y in ys)>=2:
            if end-ys[-1] > .89*dy:
                ys.append(end)
            boxes = join_slots(im,vertical,horizontal,xs,ys,step,dy)
        if boxes is None:
            # Horizontal and vertical UI scales may differ. Never infer
            # missing rows or weaken the normal slot separator test.
            measured = measured_rows(support,start,end,step)
            if measured:
                ys,dy = measured
                boxes = join_slots(im,vertical,horizontal,xs,ys,step,dy)
        if boxes is not None:
            panels.append((left,xs[-1],end))
            yield boxes,dy


def grid_boxes(im, manual=None, *, gray=None):
    if manual:
        if isinstance(manual[0],int):
            cols, rows = manual
            xs = np.linspace(0, im.shape[1], cols+1).round().astype(int).tolist()
            ys = np.linspace(0, im.shape[0], rows+1).round().astype(int).tolist()
        else:
            xs,ys = manual
        return [(l,t,r-l,b-t) for t,b in zip(ys,ys[1:]) for l,r in zip(xs,xs[1:])
                if occupied(im[t:b,l:r])]
    if gray is None:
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


def cards(im, gray=None):
    if gray is None:
        gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    best = []
    # Prefer the tighter components on a tie. A dim background can
    # otherwise merge a few pixels of the mailbox into an attachment.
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
        if len(boxes) >= len(best):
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


def find_saved(im, samples, boxes, gray=None):
    # Recover learned cards even where the screenshot lacks closed cell borders.
    if not samples:
        return boxes
    heights = [h for _, _, _, h in boxes]
    if gray is None:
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
        percent = None
        for pic in (band,cv.resize(band,(47,18),interpolation=cv.INTER_CUBIC)):
            text = read(digits,pic).replace(' ','')
            if re.fullmatch(r'[0-9]{1,3}%',text) and int(text[:-1])<=100:
                # A tiny x can look like %. Compare the normalized reading
                # before replacing the entire stack with a single item.
                if unit>=65 or percent is not None:
                    return True
                percent = int(text[:-1]),digits.MeanTextConf()
            elif number(text):
                return bool(percent and (number(text)!=percent[0] or digits.MeanTextConf()<=percent[1]))
        return percent is not None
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


@lru_cache(maxsize=2)
def raster_templates(mail):
    w,h = (8,11) if mail else (7,9)
    templates = []
    for c in '0123456789x':
        a = np.zeros((h+2,w+2),np.uint8)
        if c=='x':
            x0,y0 = (1,5) if mail else (1,3)
            x1,y1 = (7,12) if mail else (6,9)
            cv.line(a,(x0,y0),(x1,y1),255)
            cv.line(a,(x1,y0),(x0,y1),255)
        else:
            points = [(1+round(x*(w-1)/7),1+round(y*(h-1)/10)) for x,y in MAIL_STROKES[c]]
            cv.polylines(a,[np.array(points,np.int32)],False,255)
        gray = cv.resize(a,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC)
        templates.append(cv.GaussianBlur(gray,(5,5),.9))
    return templates


def counter_pixels(tile,unit,chroma=2,*,local=None):
    mail = unit is None
    h,w = tile.shape[:2]
    if mail:
        band = tile[round(h*.65):]
        kx,ky = 148/w,152/h
    else:
        band = tile[:round(unit*.3),-round(min(unit*.91,w*.88)):]
        kx = ky = 152/unit
    if local:
        # Opening removes the narrow digit strokes but keeps the artwork.
        # Limit the gain where the background is almost white.
        radius = max(1,round(2*(h if mail else unit)/76))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
        level = band.min(2)
        bg = cv.morphologyEx(level,cv.MORPH_OPEN,kernel)
        if local=='relative':
            bg = bg.astype(np.float32).clip(70,185)
            ink = np.clip((level-bg)*255/(255-bg)-40,0,180).astype(np.uint8)
        else:
            ink = cv.subtract(level,bg).clip(max=180)
    else:
        a = band.astype(np.int16)
        ink = np.clip(a.min(2)-np.ptp(a,axis=2)*chroma-46,0,180).astype(np.uint8)
    ink[(ink>60).mean(1)>.75] = 0
    im = cv.resize(ink,None,fx=kx,fy=ky,interpolation=cv.INTER_CUBIC)
    if im.shape[0]<30 or im.shape[1]<50:
        return
    return cv.GaussianBlur(im,(5,5),.84)


@lru_cache(maxsize=1)
def percent_template():
    # Unlike the short x, a percentage reaches the top of the digits.
    mark = np.zeros((11,9),np.uint8)
    cv.line(mark,(1,9),(7,1),255)
    cv.circle(mark,(2,2),1,255)
    cv.circle(mark,(6,8),1,255)
    return cv.GaussianBlur(cv.resize(mark,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC),(5,5),.9)


def percent_counter(img):
    """Veto an apparent x only when a percent and its preceding digit fit."""
    area = img[:,-33:]
    _,score,_,(x,y) = cv.minMaxLoc(cv.matchTemplate(area,percent_template(),cv.TM_CCOEFF_NORMED))
    if score<.82 or not 6<=y<=18:
        return False
    refs = raster_templates(False)
    cross = cv.matchTemplate(area,refs[-1],cv.TM_CCOEFF_NORMED).max()
    if score<cross+.05:
        return False
    left = img.shape[1]-33+x-18
    ph,pw = refs[0].shape
    patch = img[y-2:y+ph+2,max(0,left-2):left+pw+2]
    return (patch.shape[1]>=pw and
            any(cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED).max()>=.72
                for ref in refs[:-1]))


@lru_cache(maxsize=4)
def blurred_counters(mail, reduced):
    # At low DPI the resampling filter spreads a stroke into adjacent pixels.
    return [cv.GaussianBlur(ref,(9,9),1.2 if reduced else .5)
            for ref in raster_templates(mail)]


def anchored_count(img, mail, size, cut=0, *, inner=False):
    """Verify an entire counter at its expected baseline and right margin.

    A loop on a digit can match x better than the actual prefix in a small
    attachment. Test each possible run length and require every glyph to
    support the same alignment, including an empty leading slot in inventory.
    """
    if size<40 or img is None:
        return
    refs = [ref[cut:] for ref in blurred_counters(mail,size<65)]
    if inner:
        # The first digit starts only eight pixels after the mail x.
        # Its left stroke can fill the template's right border at low DPI.
        # Match the interior of the cross on the same baseline as the digits.
        scores = cv.matchTemplate(img[6:,1:],refs[-1][8:24,1:16],cv.TM_CCOEFF_NORMED)
    else:
        scores = cv.matchTemplate(img,refs[-1],cv.TM_CCOEFF_NORMED)
    matches = []
    for length in (range(1,7) if mail else (7,)):
        # Positions in twice the native UI resolution, including padding.
        x0 = img.shape[1]-(30+18*length if mail else 22)
        if inner:
            x0 -= 2
        area = scores[7+cut:18+cut,max(0,x0-5):x0+6]
        if not area.size or x0<5:
            continue
        _,anchor,_,(dx,dy) = cv.minMaxLoc(area)
        if anchor<(.55 if mail and length>=2 else .79):
            continue
        if inner and (length<2 or anchor<.84):
            continue
        x,y = x0-5+dx,7+cut+dy
        digits = []
        confidence = []
        gaps = []
        complete = False
        for j in range(length):
            left = x+(16+18*j if mail else -18-16*j)
            if left<0:
                break
            center = img[y+3:y+18,left+5:left+13]
            if not mail and center.max()<55:
                complete = True
                break
            ph,pw = refs[0].shape
            patch = img[y-2:y+ph+2,max(0,left-2):left+pw+2]
            if patch.shape[0]<ph or patch.shape[1]<pw:
                break
            ranked = sorted((cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED).max(),i)
                            for i,ref in enumerate(refs[:-1]))
            s,d = ranked[-1]
            gap = s-ranked[-2][0]
            if not mail and s<.5 and center.max()<95:
                complete = True
                break
            if s<.72 or gap<.04:
                break
            digits.append(str(d))
            confidence.append(s)
            gaps.append(gap)
        else:
            complete = mail
        if not complete or not digits:
            continue
        if inner and (min(confidence)<.79 or min(gaps)<.05):
            continue
        if len(digits)==1 and (min(confidence)<.86 or min(gaps)<.1):
            continue
        if np.mean(confidence)<.82 or (min(confidence)<.78 and min(gaps)<.07):
            continue
        value = ''.join(digits if mail else reversed(digits))
        if not value.startswith('0'):
            matches.append(int(value))
    if len(matches)==1:
        return matches[0]


def counter_fallback(tile, unit, img):
    """Require a complete run before letting OCR read a partial number."""
    mail = unit is None
    size = len(tile) if mail else unit
    value = anchored_count(img,mail,size)
    if value or img is None:
        return value
    if mail:
        # Attachment artwork can cover the ascenders. Both crops must still
        # identify the x, the length of the run and all of its digits.
        value = anchored_count(img,True,size,cut=6)
        if value and value>=10 and value==anchored_count(img,True,size,cut=8):
            return value
    elif size<65:
        # A reduced white stroke can acquire the tint of the underlying icon.
        # Recover a lost leading digit only with the same marker and spacing.
        soft = counter_pixels(tile,unit,chroma=.5)
        if soft is not None and not percent_counter(soft):
            value = raster_digits(soft,False) or anchored_count(soft,False,size)
            if value and value>=10:
                return value
    if size<40 or img.max()<45:
        return
    if mail:
        if size<65:
            value = reduced_mail_count(tile,size)
            if value:
                return value
        value = anchored_count(img,True,size,inner=True)
        if value:
            contrast = counter_pixels(tile,None,local='absolute')
            if value==anchored_count(contrast,True,size,inner=True):
                return value
        return
    return contrast_count(tile,unit,img,soft if size<65 else None)


def reduced_mail_count(tile,size):
    # Use a stricter margin per glyph after local enhancement. A
    # high overall score must not resolve a tie on the last digit.
    contrast = counter_pixels(tile,None,local='absolute')
    value = anchored_count(contrast,True,size)
    strict = raster_digits(contrast,True,strict=True)
    if value and strict and value!=strict:
        return
    if (value or strict or 0)>=10:
        return value or strict
    soft = counter_pixels(tile,None,chroma=.5)
    cut = anchored_count(soft,True,size,cut=6)
    if cut and cut>=10 and cut==anchored_count(soft,True,size,cut=8):
        return cut


def same_pitch_count(img,unit):
    """Verify the entire inventory run without moving individual digits."""
    if img is None:
        return
    refs = blurred_counters(False,unit<65)
    right = img.shape[1]-22
    marks = cv.matchTemplate(img,refs[-1],cv.TM_CCOEFF_NORMED)
    rows,cols = np.where(marks[6:19,right-4:right+5]>=.79)
    if not len(rows):
        return
    scores = np.stack([cv.matchTemplate(img,ref,cv.TM_CCOEFF_NORMED)
                       for ref in refs[:-1]],axis=2)
    matches = set()
    for y,x in zip(rows+6,cols+right-4):
        values = []
        digits = ''
        # The x and all digits must fit one offset. Also require a
        # clear end to the run, or the leading digit may have been lost.
        for left in range(x-18,-1,-16):
            rated = scores[y,left]
            d = rated.argmax()
            best = rated[d]
            if best<.54 or img[y+3:y+19,left+4:left+14].max()<50:
                if len(digits)>1 and digits[0]!='0' and np.mean(values)>=.82:
                    matches.add(int(digits))
                break
            if best<.76 or best-np.partition(rated,-2)[-2]<.05:
                break
            digits = str(d)+digits
            values.append(best)
    if len(matches)==1:
        return matches.pop()


def joint_count(tile,unit,img,soft,relative,absolute):
    # Two contrast filters can make the same mistake. Require independent
    # support on the original colour image too.
    if soft is None:
        soft = counter_pixels(tile,unit,chroma=.5)
    raw = {same_pitch_count(pic,unit) for pic in (img,soft)}-{None}
    if len(raw)!=1:
        return
    local = {same_pitch_count(pic,unit) for pic in (relative,absolute)}-{None}
    if raw==local:
        return raw.pop()


def contrast_count(tile,unit,img,soft):
    # A top-hat filter can lose a stroke in a bright patch. Require
    # confirmation from a different normalization or an untouched crop.
    relative = counter_pixels(tile,unit,local='relative')
    absolute = counter_pixels(tile,unit,local='absolute')
    if relative is None or absolute is None or percent_counter(relative) or percent_counter(absolute):
        return
    def complete(pic):
        return anchored_count(pic,False,unit) or raster_digits(pic,False,strict=True)
    a,b = complete(relative),complete(absolute)
    if a and b:
        return a if a==b else None
    proposed = a or b
    if proposed and unit<65:
        for pic in (img,soft):
            if pic is None or percent_counter(pic):
                continue
            if (proposed==anchored_count(pic,False,unit,cut=6) and
                    proposed==anchored_count(pic,False,unit,cut=8)):
                return proposed
    checked = joint_count(tile,unit,img,soft,relative,absolute)
    if checked and (not proposed or checked==proposed):
        return checked


def raster_count(tile,unit=None):
    img = counter_pixels(tile,unit)
    if img is not None and (unit is None or not percent_counter(img)):
        return raster_digits(img,unit is None)


def raster_digits(img,mail,strict=False):
    """Match a pixel-aligned counter as one run at twice the UI resolution.
    A prefix in mail and a suffix in inventory anchor the digit positions.
    A thin 1 may leave a wide gap, so do not split at blank columns.
    """
    if img is None:
        return
    refs = raster_templates(mail)
    xs = cv.matchTemplate(img,refs[-1],cv.TM_CCOEFF_NORMED)
    if mail:
        # x starts 8 pixels before the digits, which end near x=66.
        offset = 0
        xs = xs[:,:-18]
    else:
        offset = xs.shape[1]-14
        xs = xs[:,offset:]
    _,score,_,(x,y) = cv.minMaxLoc(xs)
    x += offset
    if score<(.60 if mail else .73):
        return
    if mail:
        count = round((img.shape[1]-x-30)/18)
        if not 1<=count<=6 or abs(img.shape[1]-x-30-18*count)>7:
            return
    else:
        count = 7
    digits = ''
    strengths,margins = [],[]
    obscured = False
    for j in range(count):
        left = x+(16+18*j if mail else -18-16*j)
        if left<0:
            return
        ph,pw = refs[0].shape
        patch = img[max(0,y-2):y+ph+2,max(0,left-2):left+pw+2]
        if not mail and patch[:,6:-6].max()<55:
            break
        if patch.shape[0]<ph or patch.shape[1]<pw:
            return
        vals = sorted(((cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED).max(),d)
                       for d,ref in enumerate(refs[:10])),reverse=True)
        s,d = vals[0]
        if not mail and score>=.87 and s<.80:
            # A bright cap on the item can overlap the baseline. Verify the
            # top of a narrow 1 or the open lower loop of a 5 separately.
            if digits and s<.4 and np.count_nonzero(patch[4:13,5:-5]>55)<4:
                break
            if (digits and d in (1,5) and s>=.47 and s-vals[1][0]>=.02
                    and patch[4:16,5:-5].max()>=80):
                top = sorted((cv.matchTemplate(patch[:19],ref[:15],cv.TM_CCOEFF_NORMED).max(),i)
                             for i,ref in enumerate(refs[:10]))
                if top[-1][1]==d and top[-1][0]-top[-2][0]>=.12:
                    # A small pitch error grows toward the left of long
                    # counters. Do not promote a weak partial stroke there.
                    if d==1 and len(digits)>=2 and s<.69 and top[-1][0]<.80:
                        return
                    if s<.6 and d!=1 and top[-1][0]>.68:
                        obscured = True
                    s = max(s,top[-1][0])
        strengths.append(float(s))
        margins.append(float(s-vals[1][0]))
        if s<(.68 if obscured else .69) or s-vals[1][0]<.032:
            return
        digits += str(d)
    if not mail:
        digits = digits[::-1]
    if digits and not digits.startswith('0'):
        if strict and (min(margins)<.068 or min(strengths)<.78 or not 7<=y<=17):
            return
        if obscured:
            # Only accept a partly covered interior glyph when the visible
            # digits on both sides also support the complete run.
            if len(digits)<3 or min(strengths[0],strengths[-1])<.85 or min(margins)<.1:
                return
            return int(digits)
        if mail and min(strengths)>=.76 and (np.mean(strengths)>=.805 or
                                               (min(strengths)>.79 and min(margins)>.05)):
            return int(digits)
        if not mail and digits in ('2','5','6') and score>=.89 and min(strengths)>=.75 and min(margins)>=.13:
            return int(digits)
        if len(digits)>=2 and score>=.89 and min(margins)>=.068 and min(strengths)>=.70:
            return int(digits)
        if (min(strengths)<.85 and min(margins)<.05) or np.mean(strengths)<.85:
            return
        return int(digits)


@lru_cache(maxsize=1)
def inventory_strokes():
    """Render the small inventory typeface at 3x to allow fractional offsets."""
    # The inventory's 2, 3 and 5 have shorter middle strokes than in mail.
    alternate = {
        '2': [(3,11),(3,8),(5,5),(18,5),(20,8),(20,14),(18,16),(5,19),
              (3,21),(3,29),(20,29)],
        '3': [(3,11),(3,8),(5,5),(18,5),(20,8),(20,14),(18,17),(10,17),
              (18,17),(20,20),(20,26),(18,29),(5,29),(3,26),(3,23)],
        '5': [(20,5),(4,5),(4,15),(18,15),(20,18),(20,26),(18,29),(5,29),
              (3,26),(3,23)],
    }
    refs = []
    for digit in '0123456789':
        points = alternate.get(digit) or [
            (round(3.2+x*2.4),round(5+y*2.4)) for x,y in MAIL_STROKES[digit]]
        ref = np.zeros((36,24),np.uint8)
        cv.polylines(ref,[np.array(points,np.int32)],False,255,2)
        refs.append(ref)
    # A pixel-aligned 7x9 font has a different middle stroke on 5.
    block = np.zeros_like(ref)
    points = [(3+3*round(x*6/7),5+3*round(y*8/10)) for x,y in MAIL_STROKES['5']]
    cv.polylines(block,[np.array(points,np.int32)],False,255,2)
    refs.append(block)
    cross = np.zeros_like(ref)
    cv.line(cross,(5,11),(18,29),255,3)
    cv.line(cross,(5,29),(18,11),255,3)
    return [cv.GaussianBlur(ref,(9,9),1.7) for ref in [*refs,cross]]


def scaled_inventory_count(tile, unit):
    """Align the small x first. Reject the entire number on any uncertain glyph."""
    w = tile.shape[1]
    band = tile[:round(unit*.295),-round(min(unit*.91,w*.88)):].astype(np.int16)
    if min(band.shape[:2])<6:
        return
    ink = np.clip(band.min(2)-np.ptp(band,axis=2)*2-53,0,180).astype(np.uint8)
    ink[(ink>60).mean(1)>.75] = 0
    zoom = 3*76/unit
    enlarged = cv.resize(ink,None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
    if enlarged.shape[0]<40 or enlarged.shape[1]<62:
        return
    image = cv.GaussianBlur(enlarged,(7,7),1.2)
    refs = inventory_strokes()
    scores = cv.matchTemplate(image[:,-38:],refs[-1],cv.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv.minMaxLoc(scores)
    if score<.82:
        return
    # The x is narrower than a digit. Keep the same pitch and baseline
    # for the entire stack counter, even when two digits touch.
    x += image.shape[1]-38
    text = ''
    weakest = 1.
    for i in range(7):
        left = x-round(22.5+i*24.5)
        if left<0:
            return
        patch = image[max(0,y-3):y+39,max(0,left-4):left+28]
        if patch[:,6:-6].max()<45:
            break
        values = [cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED).max() for ref in refs[:-1]]
        values[5] = max(values[5],values.pop())
        matches = sorted((v,d) for d,v in enumerate(values))
        best,digit = matches[-1]
        margin = .05 if score>=.90 and best>=.85 else .065
        gap = best-matches[-2][0]
        if best<.76 or gap<margin or (best<.78 and gap<.12):
            return
        weakest = min(weakest,best)
        text = str(digit)+text
    # Small pitch errors accumulate on long counters. Let the independent
    # outline/OCR readers handle them unless every stroke is well aligned.
    if len(text)>=3 and weakest<.82:
        return
    if text and not text.startswith('0'):
        return int(text)


@lru_cache(2)
def native_glyphs(mail):
    w,h = (8,11) if mail else (7,9)
    refs=[]
    for c in '0123456789x':
        im=Image.new('L',(w,h))
        pen=ImageDraw.Draw(im)
        if c=='x':
            pen.line((0,0,w-2,w-1),255)
            pen.line((0,w-1,w-2,0),255)
        else:
            pen.line([(round(x*(w-1)/7),round(y*(h-1)/10)) for x,y in MAIL_STROKES[c]],255)
        refs.append(np.asarray(im))
    return np.array(refs,np.float32)


def cubic_weights(delta):
    a=abs(delta)
    return np.where(a<1,1-2.5*a*a+1.5*a**3,np.where(a<2,-.5*(a-1)*(a-2)**2,0))


def centered_rows(a):
    a=a-a.mean(-1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-5)


@lru_cache(6)
def native_layouts(unit,mail):
    """Project glyphs onto the captured grid with a common subpixel offset."""
    # Sample once in native pixels. Upscaling a missing stroke can make
    # a clipped digit look like a different, sharply printed one.
    s=unit/76
    refs=native_glyphs(mail)
    _,h,w=refs.shape
    dx,dy=np.meshgrid(np.arange(-1.25,1.26,.25),np.arange(-1.25,1.26,.25))
    dx,dy=dx.ravel(),dy.ravel()
    layouts=[]
    for i in range(6):
        for cross in ((False,True) if mail else (i==0,)):
            if mail:
                x0=-16-9*i if cross else -17-9*i
                y0=-16 if cross else -19
            else:
                x0=-10 if cross else -11-8*i
                y0=9 if cross else 7
            def grid(start,n,shift,width):
                center=(start+n/2)*s+shift
                k=round(width*s)
                idx=np.floor(center-k/2+.5).astype(int)[:,None]+np.arange(k)
                off=idx[:,:,None]+.5-(shift[:,None,None]+(start+np.arange(n)+.5)*s)
                return idx,cubic_weights(off).astype(np.float32)
            x,kx=grid(x0,w-1 if cross else w,dx,w+1)
            y,ky=grid(y0,w if cross else h,dy,h+3)
            bank=refs[-1:,:w,:w-1] if cross else refs[:-1]
            data=ky[:,None]@bank@kx[:,None].transpose(0,1,3,2)
            layouts.append((x,y,centered_rows(data.reshape(*data.shape[:2],-1))))
    return layouts


def glyph_edges(rows,h,w):
    """Compare strokes on the captured grid without interpolating the tile."""
    patch = rows.reshape(-1,h,w)
    dx = np.diff(patch,axis=2).reshape(len(patch),-1)
    dy = np.diff(patch,axis=1).reshape(len(patch),-1)
    return centered_rows(np.concatenate((dx,dy),axis=1)).reshape(*rows.shape[:-1],-1)


def native_count(tile,unit,*,edges=False):
    """Accept a complete small multi-digit run only at one shared pitch."""
    mail=unit is None
    u=round(len(tile) if mail else unit)
    if not 45<=u<=68 or len(tile)<(.75 if mail else .30)*u or tile.shape[1]<.75*u:
        return
    scores=[]
    levels=[]
    light=tile.min(2).astype(np.float32)
    positions = None
    independent = []
    for x,y,ref in native_layouts(u,mail):
        if x.min() < -light.shape[1]:
            break
        patch=light[y[:,:,None],x[:,None,:]].reshape(len(x),-1)
        score=np.einsum('ijk,ik->ij',ref,centered_rows(patch))
        score[patch.std(-1)<12]=0
        if edges:
            if positions is not None:
                independent.append(score.max(0))
                score,patch,ref = score[positions],patch[positions],ref[positions]
            h,w = y.shape[1],x.shape[1]
            shape = np.einsum('ijk,ik->ij',glyph_edges(ref,h,w),glyph_edges(patch,h,w))
            if not scores:
                # A brightness gradient may mask the short ×. Only keep
                # offsets supported by both its edges and luminance.
                positions = (score[:,0]>=.65)&(shape[:,0]>=.80)
                if not positions.any():
                    return
                score,patch = shape[positions],patch[positions]
            else:
                # Require the same digit from its strokes and brightness.
                shape[shape.argmax(1)!=score.argmax(1)] = 0
                score = np.minimum(score,shape)
        scores.append(score)
        levels.append(patch)
        if not mail and len(scores)==1 and score.max()<.80:
            return

    # Mail starts with a cross, inventory ends with one. Check all
    # plausible lengths, including the space before the leading digit.
    readings=set()
    for n in range(2,len(scores)//2 if mail else len(scores)-1):
        marker=scores[2*n+1 if mail else 0][:,0]
        if marker.max()<.80:
            continue
        digits=np.stack(scores[:2*n:2] if mail else scores[1:n+1],axis=1)
        values=digits.max(2)
        j=(values.sum(1)+marker).argmax()
        if marker[j]<.80 or values[j].min()<.76 or values[j].mean()<.85:
            continue
        if not mail and (scores[n+1][j].max()>.4 or
                         (levels[n+1][j]>125).mean()>.15):
            continue
        if edges and (levels[n+1][j].std()>18 or values[j].min()<.80):
            continue
        run=digits[j]
        if (values[j]-np.partition(run,-2,axis=-1)[:,-2]).min()<.04:
            continue
        if edges:
            # Check each digit again without the phase imposed by the ×.
            best = np.stack(independent[:n])
            if not np.array_equal(best.argmax(1),run.argmax(1)):
                continue
            if best.max(1).min()<.85 or (best.max(1)-np.partition(best,-2,axis=1)[:,-2]).min()<.068:
                continue
        text=''.join(str(k) for k in run.argmax(-1)[::-1])
        if not text.startswith('0'):
            readings.add(int(text))
    if len(readings)==1:
        return readings.pop()


def contrast_native_count(tile,unit):
    """Validate a small white run on bright art at two background scales."""
    if not 45<=round(unit)<=68:
        return
    level = tile[:round(.32*unit)].min(2)
    result = None
    for span in (5,3):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(span,span))
        bg = cv.morphologyEx(level,cv.MORPH_OPEN,kernel).astype(np.float32)
        # Estimate the coverage of white ink. Limit gain over near-white
        # highlights and require both projections to preserve the same run.
        ink = (level-bg)*255/(255-bg).clip(25)
        value = native_count(ink[:,:,None],unit)
        if not value or (result and value!=result):
            return
        result = value
    return result


def half_pitch_counter(tile, *, replacing=False):
    """Check both axes of a possible 2x2 slot before accepting a small run."""
    h,w = tile.shape[:2]
    vertical,horizontal = h/2,w*38/74
    if not 45<=vertical<=68 or abs(vertical-horizontal)>2:
        return
    if replacing:
        # A downsampled category divider can lose its absolute brightness.
        # Require a ridge across the card, clear of the side borders.
        band = tile[:,w//12:-w//12]
        rows = slice(round(.135*h),round(.18*h))
        above = band[rows.start-2:rows.stop-2]
        below = band[rows.start+2:rows.stop+2]
        contrast = band[rows].astype(np.int16)-(above.astype(np.int16)+below)/2
        if (contrast.min(2)>18).mean(1).max()<.7:
            return
    def at(step):
        if replacing:
            # A conflicting reading needs agreement on glyph strokes as
            # well as luminance, including the cross and leading space.
            value = native_count(tile,step)
            if value and native_count(tile,step,edges=True)==value:
                return value
            return
        return native_count(tile,step) or contrast_native_count(tile,step)
    value = at(vertical)
    if value and (round(vertical)==round(horizontal) or value==at(horizontal)):
        return value


def possible_leading_digit(tile, unit, digit):
    """Check for a second glyph before trusting a reduced single-digit run.

    Align only on the proposed digit and ×. The slot to their left must
    independently support both halves of the same glyph at that offset.
    This is a veto, never a prediction of the hidden digit.
    """
    h,w = tile.shape[:2]
    if not 45<=h<=68 or abs(h-unit)>2 or w<.9*h:
        return False
    light = tile[:round(h*.3)].min(2).astype(np.float32)
    if light[:, -round(h*.36):-round(h*.25)].max()<125:
        return False

    def edges(patch,ref):
        rows,cols = patch.shape[-2:]
        ink = glyph_edges(patch.reshape(len(patch),-1),rows,cols)
        bank = glyph_edges(ref.reshape(len(patch),ref.shape[1],-1),rows,cols)
        return np.einsum('ijk,ik->ij',bank,ink)

    marker,last,leading = native_layouts(h,False)[:3]
    x,y,ref = marker
    cross = edges(light[y[:,:,None],x[:,None,:]],ref)[:,0]
    if cross.max()<.70:
        return False
    x,y,ref = last
    scores = edges(light[y[:,:,None],x[:,None,:]],ref)
    j = (cross+scores[:,digit]).argmax()
    if cross[j]<.70 or scores[j,digit]<.80 or scores[j].argmax()!=digit:
        return False
    x,y,ref = leading
    patch = light[y[j,:,None],x[j,None,:]][None]
    refs = ref[j:j+1].reshape(1,10,*patch.shape[-2:])
    middle = patch.shape[1]//2
    match = edges(patch,refs)
    for part in (slice(None,middle),slice(middle,None)):
        half = patch[:,part]
        if half.std()<20:
            return False
        match = np.minimum(match,edges(half,refs[:,:,part]))
    return match.max()>=.60


def intact_stack_counter(tile,unit):
    """Distinguish a pixel-aligned inventory × from a spurious OCR percent.

    A confirmed suffix rules out durability even when the number is damaged.
    Return (None, False) for that conflict, None for no independent evidence.
    """
    if not 72<=unit<=80 or tile.shape[0]<19 or tile.shape[1]<40:
        return
    # Both diagonal strokes must stand out against their own surroundings.
    # Search within the tile, allowing a slightly cropped right edge.
    band = tile[5:19,-15:]
    light = band.min(2)
    cross = native_glyphs(False)[-1,:7,:6]>0
    scores = cv.matchTemplate(light,cross.astype(np.uint8),cv.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv.minMaxLoc(scores)
    if score<.72 or y<2:
        return
    patch = band[y:y+7,x:x+6]
    # The two diagonal lines may share the middle pixel or touch side by side.
    mark = cross.copy()
    mark[3,2] = patch[3,2].min()>=patch[cross].min()
    if patch[mark].min()<200 or np.ptp(patch[mark])>3 or int(patch[~mark].max())+12>patch[mark].min():
        return
    # Match every stroke in the original RGB pixels. The digits can be
    # darker than the suffix, but must all have the same neutral ink.
    right,top = tile.shape[1]-15+x-2,5+y-2
    refs = native_glyphs(False)[:10]>0
    digits = ''
    tone = None
    while right>=7:
        cell = tile[top:top+9,right-7:right]
        lower = cell[4:].astype(np.int16)
        # An empty leading slot must also be clear above the baseline.
        if (digits and lower.max()<tone-30 and not (cell==tone).all(2).any()
                and np.abs(np.diff(lower,axis=1)).max()<=18):
            if not digits.startswith('0'):
                return int(digits),False
            break
        if len(digits)>=6:
            break
        if tone is None:
            neutral = cell[(np.ptp(cell,axis=2)<=1)&(cell.min(2)>=180)]
            if not len(neutral):
                break
            tone = int(np.bincount(neutral[:,0]).argmax())
        mask = (cell==tone).all(2)
        matches = np.flatnonzero((refs==mask).all((1,2)))
        if len(matches)==1:
            digit = str(matches[0])
        else:
            # Flat and rounded terminals occur on the open ends of 3.
            flat = refs[3].copy()
            flat[[0,8],0] = True
            flat[[1,7],0] = False
            if not np.array_equal(mask,flat):
                break
            digit = '3'
        digits = digit+digits
        right -= 8
    return None,False


def complete_weak_count(tile,unit,qty,original):
    """Verify a zero-confidence result at one offset, or veto conflicting evidence."""
    h,w = tile.shape[:2]
    if not 45<=h<=80 or abs(h-unit)>2 or w<.9*h:
        return qty
    light = tile.min(2).astype(np.float32)
    scores = []
    for x,y,ref in native_layouts(round(unit),False):
        if x.min() < -w:
            break
        patch = light[y[:,:,None],x[:,None,:]].reshape(len(x),-1)
        def edges(a):
            return glyph_edges(a,y.shape[1],x.shape[1])
        tone = np.einsum('ijk,ik->ij',ref,centered_rows(patch))
        shape = np.einsum('ijk,ik->ij',edges(ref),edges(patch))
        scores.append((tone,shape,patch))
    readings = set()
    for n in range(1,len(scores)-1):
        run = scores[:n+1]
        j = sum(a.max(1)+b.max(1) for a,b,_ in run).argmax()
        a,b,_ = run[0]
        if min(a[j,0],b[j,0])<.85:
            continue
        a,b,space = scores[n+1]
        if space[j].max()>170 or max(a[j].max(),b[j].max())>.4:
            continue
        text = ''
        for a,b,patch in run[1:]:
            k = a[j].argmax()
            mix = (a[j]+b[j])/2
            if (b[j].argmax()!=k or a[j,k]<.8 or b[j,k]<.9 or patch[j].std()<20
                    or mix[k]-np.partition(mix,-2)[-2]<.04):
                break
            text = str(k)+text
        if len(text)==n and not text.startswith('0'):
            readings.add(int(text))
    if not readings:
        return qty if qty==original else None
    if len(readings)!=1:
        return None
    value = readings.pop()
    # A single glyph can contradict OCR but cannot supply a different single.
    if value<10:
        return qty if value==qty else None
    intact = intact_stack_counter(tile,unit)
    native = native_count(tile,unit,edges=True)
    if (intact and intact[0] and intact[0]!=value) or (native and native!=value):
        return None
    return value


def inventory_quantity(tile,digits,unit,in_panel,weak=None):
    # The right-aligned counter survives even when a crop omits the grid.
    img = counter_pixels(tile,unit)
    if img is not None and percent_counter(img):
        return 1, True
    scaled = native_count(tile,unit) or raster_digits(img,False)
    if not scaled and in_panel:
        scaled = scaled_inventory_count(tile,unit)
    if not scaled:
        scaled = counter_fallback(tile,unit,img)
    if not scaled:
        scaled = contrast_native_count(tile,unit)
    if not scaled and not in_panel and 1.03*unit<tile.shape[1]*76/74<1.15*unit:
        # With a cropped top or bottom edge the width still gives the pitch.
        scaled = raster_count(tile,tile.shape[1]*76/74)
    if scaled:
        return scaled, False
    if in_panel and has_durability(tile,digits,unit):
        return 1, True
    outline = outline_count(tile,unit)
    if outline and outline[1]>=.83:
        return outline[0], False
    qty = count(tile,digits,weak) if weak is not None else count(tile,digits)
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


def count(tile, digits, weak=None):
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
        confidence,value = max(guesses,key=lambda pair:pair[0])
        if weak is not None and confidence==0 and 0<value<10:
            weak.append(value)
        return value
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
    selected = icons[top].reshape(len(top),-1,3)
    y,x = np.nonzero(keep)
    offsets = (y+7)*32+x+3
    best = np.zeros(len(top),np.float32)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            area = np.take(selected,offsets+32*dy+dx,axis=1)
            data = area.reshape(len(top),-1).astype(np.float32)-33
            scores = np.einsum('ij,j->i',data,target)/np.maximum(np.sqrt(np.einsum('ij,ij->i',data,data)),1)
            np.maximum(best,scores,out=best)
    ranked = {}
    aliases = artwork_groups()[1]
    for i,score in zip(top,best):
        for name in aliases[i]:
            ranked[name] = max(score,ranked.get(name,0))
    return ranked


def colour_blocks(images):
    # Pool into 4x4 blocks so several offsets can share a compact catalogue.
    blocks = images.reshape(-1,4,4,6,4,3).mean(axis=(2,4),dtype=np.float32)
    vectors = (blocks-33).reshape(len(images),-1)
    return vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1)


@lru_cache(maxsize=1)
def colour_index():
    return colour_blocks(icon_index()[1][:,8:24,4:28])


def central_icon_scores(tile, mail):
    """Retain the central-patch search for manual suggestions on weak matches."""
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
    rough = np.einsum('ij,kj->ki',colour_index(),colour_blocks(patches))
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


@lru_cache(maxsize=1)
def artwork_groups():
    """Compare identical sprites once, keeping every possible catalogue name."""
    names, icons, _ = icon_index()
    first = {}
    aliases = []
    for i, image in enumerate(icons):
        key = first.setdefault(image.tobytes(), i)
        labels = [] if key == i else aliases[key]
        if names[i] not in labels:
            labels.append(names[i])
        aliases.append(labels)
    return np.array(list(first.values())), aliases


def pooled_icon_vectors(images):
    # Combine contrast and colour. A dark weapon may be only a few shades
    # lighter than the slot, so an absolute colour comparison alone is fragile.
    blocks = images.reshape(len(images),-1,4,6,4,3).mean(axis=(2,4),dtype=np.float32)
    blocks = blocks.reshape(len(images),-1,3)

    def normalize(data):
        flat = data.reshape(len(images),-1)
        return flat/np.maximum(np.linalg.norm(flat,axis=1,keepdims=True),1)

    contrast = normalize(blocks-blocks.mean(axis=1,keepdims=True))
    return normalize(contrast + .25*normalize(blocks-33))


@lru_cache(maxsize=2)
def pooled_icon_index(titled):
    unique, _ = artwork_groups()
    return pooled_icon_vectors(icon_index()[1][unique,12 if titled else 8:24,4:28])


@lru_cache(maxsize=4)
def shortlist_maps(mail,titled):
    # Start near the true scale and centre. Apply the same title mask to
    # both the captured card and the reference before scoring the catalogue.
    scales = (.52,.59,.66,.73) if mail else (.82,.91,1,1.09)
    offsets = (-1.35,0,1.35)
    poses = np.float32([(x*s,y*s,s) for y in offsets for x in offsets for s in scales])
    y0 = 12 if titled else 8
    y,x = np.mgrid[y0:24,4:28].astype(np.float32).reshape(2,1,-1)-15.5
    dx,dy,k = poses.T[:,:,None]
    maps = (poses,31.5+2*(dx+k*x),31.5+2*(dy+k*y))
    for array in maps:
        array.setflags(write=False)
    return maps


def icon_shortlist(pic, mail, titled):
    poses,u,v = shortlist_maps(mail,titled)
    patches = cv.remap(pic,u,v,cv.INTER_LINEAR)
    vectors = pooled_icon_vectors(patches.reshape(len(poses),-1,24,3))
    scores = np.einsum('ij,kj->ki',pooled_icon_index(titled),vectors)
    count = min(14,scores.shape[1])
    top = np.argpartition(scores.max(0),-count)[-count:]
    return artwork_groups()[0][top], poses[scores[:,top].argmax(0)]


def visible_art(x,y,mail,titled,tall):
    # Coordinates are in the captured slot, not the shifted reference.
    # Mask the title, padlock, stack count, weight and status badges.
    if mail:
        return (y<6.1) | (x<-11)
    if titled:
        return (y>-6)&(y<11.5)&(x>-12)
    if tall:
        return (y>-10.5)&(y<11)
    return (y>-7.25)&((y>-5)|(x>-7))&(y<7.7)


def fitted_icons(pic, mail, titled, tall):
    """Refine the shortlist by subpixel translation and scale on the visible artwork."""
    keys,poses = icon_shortlist(pic,mail,titled)
    aliases = artwork_groups()[1]
    y,x = np.mgrid[2:30,2:30].astype(np.float32).reshape(2,1,-1)-15.5
    # A two-pixel margin keeps the blur kernel inside each reference.
    refs = icon_index()[1][keys].astype(np.float32)
    smooth = cv.GaussianBlur(refs.reshape(-1,32,3),(5,5),.7)
    refs = smooth.reshape(-1,32,32,3)[:,2:30,2:30].reshape(len(keys),-1,3)-33
    image = cv.GaussianBlur(pic,(7,7),.76 if mail else 1.3).astype(np.float32)-33
    # One unit of motion in reference coordinates equals two image pixels.
    gx = cv.Sobel(image,-1,1,0,scale=.25)
    gy = cv.Sobel(image,-1,0,1,scale=.25)

    def dot(a,b):
        return np.einsum('ijk,ijk->i',a,b)

    for step in range(4):
        dx,dy,k = poses.T[:,:,None]
        u,v = k*x+dx,k*y+dy
        visible = visible_art(u,v,mail,titled,tall)&(abs(u)<15)&(abs(v)<15)
        mask = visible[:,:,None]
        u,v = 2*u+31.5,2*v+31.5
        target = cv.remap(image,u,v,cv.INTER_LINEAR)*mask
        ref = refs*mask
        if step==3:
            colour = dot(ref,target)/np.sqrt(np.maximum(dot(ref,ref)*dot(target,target),1))
        # Estimate the contrast independently of the background and dimming.
        count = visible.sum(1).astype(np.float32)[:,None,None].clip(1)
        ref -= mask*(np.einsum('ijk->ik',ref)[:,None]/count)
        target -= mask*(np.einsum('ijk->ik',target)[:,None]/count)
        rr,rt = dot(ref,ref),dot(ref,target)
        if step==3:
            detail = rt/np.sqrt(np.maximum(rr*dot(target,target),1))
            scores = np.maximum(.55*detail+.45*colour,.9*detail+.1*colour-.006)
            break
        # Gauss-Newton step for (dx, dy, scale). A small diagonal term keeps
        # the solve stable even on flat or nearly one-dimensional artwork.
        gain = (rt/np.maximum(rr,1)).clip(.6,1.4)
        residual = ref*gain[:,None,None]-target
        ix = cv.remap(gx,u,v,cv.INTER_LINEAR)*mask
        iy = cv.remap(gy,u,v,cv.INTER_LINEAR)*mask
        ds = ix*x[:,:,None]+iy*y[:,:,None]
        jac = np.stack((ix,iy,ds),axis=1).reshape(len(keys),3,-1)
        hessian = jac@jac.transpose(0,2,1)
        hessian[:,range(3),range(3)] += 100
        rhs = jac@residual.reshape(len(keys),-1,1)
        delta = np.linalg.solve(hessian,rhs)[:,:,0]
        poses += delta.clip([-.9,-.9,-.065],[.9,.9,.065])
        poses[:,2] = poses[:,2].clip(*((.45,.8) if mail else (.7,1.17)))
    ranked = {}
    for key,score in zip(keys,scores):
        for name in aliases[key]:
            ranked[name] = max(score,ranked.get(name,0))
    return ranked


def registered_icons(tile, mail=False, titled=False):
    mode = cv.INTER_AREA if len(tile)>=64 else cv.INTER_LINEAR
    pic = cv.resize(tile,(64,64),interpolation=mode)
    pic = cv.GaussianBlur(pic,(3,3),.48)
    ranked = fitted_icons(pic,mail,titled,len(tile)>1.35*tile.shape[1])
    if mail and max(ranked.values(),default=0)<.965:
        # Attachments keep the proportions of a 1x2 or 2x1 item in a
        # square frame. Retry only when its silhouette supports that shape.
        background = np.median(pic[3:7,5:-5],axis=(0,1))
        y,x = np.where(np.max(abs(pic[7:46,7:57]-background),axis=2)>10)
        if len(y)>=20:
            ratio = x.std()/max(y.std(),1)
            if ratio<.75 or ratio>1.33:
                crop = pic[:,16:48] if ratio<.75 else pic[16:48]
                retry = fitted_icons(cv.resize(crop,(64,64)),True,False,False)
                for name,score in retry.items():
                    ranked[name] = max(ranked.get(name,0),score-.01)
    return ranked


@lru_cache(maxsize=4096)
def rounded_aliases(key):
    """Some exports of the same art differ by one RGB level after scaling."""
    unique,aliases = artwork_groups()
    index = pooled_icon_index(False)
    rough = np.einsum('ij,j->i',index,index[np.searchsorted(unique,key)])
    refs = icon_index()[1]
    labels = list(aliases[key])
    for other in unique[rough>.998]:
        if other!=key and cv.norm(refs[key],refs[other],cv.NORM_INF)<=1:
            labels.extend(n for n in aliases[other] if n not in labels)
    return tuple(labels)


def ranked_icons(keys,scores):
    aliases = artwork_groups()[1]
    best = scores.argmax()
    ranked = {}
    for i,(key,value) in enumerate(zip(keys,scores)):
        for name in rounded_aliases(int(key)) if i==best else aliases[key]:
            ranked[name] = max(ranked.get(name,0),value)
    return ranked


@lru_cache(maxsize=2)
def aspect_poses(mail):
    scales = (.52,.59,.66,.73) if mail else (.82,.91,1,1.09)
    offsets = (-2.4,0,2.4)
    poses = np.float32([(x*s,y*s,s*min(1,k),s/max(1,k)) for y in offsets for x in offsets
                        for s in scales for k in (.8,1,1.25)])
    dx,dy,kx,ky = poses.T[:,:,None]
    y,x = np.mgrid[8:24,4:28].astype(np.float32).reshape(2,1,-1)-15.5
    return poses,cv.convertMaps(31.5+2*(dx+kx*x),31.5+2*(dy+ky*y),cv.CV_16SC2)


def aspect_shortlist(pic,mail):
    poses,maps = aspect_poses(mail)
    patches = cv.remap(pic,*maps,cv.INTER_LINEAR)
    vectors = pooled_icon_vectors(patches.reshape(len(poses),-1,24,3))
    scores = vectors @ pooled_icon_index(False).T
    count = min(14,scores.shape[1])
    top = np.argpartition(scores.max(0),-count)[-count:]
    return artwork_groups()[0][top],poses[scores[:,top].argmax(0)]


@lru_cache(maxsize=1)
def icon_coordinates():
    return np.mgrid[2:30,2:30].astype(np.float32).reshape(2,1,-1)-15.5


@lru_cache(maxsize=1)
def denomination_index():
    """An amount printed on the item itself is separate from stack size."""
    by_unit = {}
    for i,label in enumerate(icon_index()[0]):
        match = re.fullmatch(r'(\d+)\s+([^\d]+)',label)
        if match:
            by_unit.setdefault(norm(match[2]),[]).append((label,i))
    return {name:group for group in by_unit.values() if len(group)>1 for name,_ in group}


@lru_cache(maxsize=256)
def denomination_choices(name):
    # Distinct values can share the same artwork at attachment size.
    # Without a readable title, do not price a denomination from shape alone.
    if not name or not name[0].isdigit():
        return ()
    group = denomination_index().get(name,())
    if not group:
        return ()
    pictures = icon_index()[1]
    refs = pictures[[i for _,i in group]].reshape(len(group),-1).astype(np.float32)
    refs = centered_rows(refs)
    labels = [label for label,_ in group]
    scores = refs@refs[labels.index(name)]
    alternatives = [label for label,score in zip(labels,scores) if label!=name and score>=.965]
    return tuple(dict.fromkeys([name]+alternatives)) if alternatives else ()


def distinct_pixels(query, target, rival):
    """Require visible differences after compensating for overall brightness."""
    def adjusted(ref):
        art = ref-33
        gain = np.sum(art*(query-33))/max(np.sum(art*art),1)
        return art*np.clip(gain,.7,1.3)+33
    a,b = adjusted(target),adjusted(rival)
    visible = np.max(abs(a-b),axis=1)>=24
    if visible.sum()<32:
        return False
    error = np.linalg.norm((query-a)[visible],axis=1)
    other = np.linalg.norm((query-b)[visible],axis=1)
    return np.mean(error<other)>=.85 and error.mean()*3<other.mean()


def projection_scores(pic,keys,poses,mail,contenders=()):
    """Check the inverse fit in card coordinates, including the outer silhouette."""
    refs = icon_index()[1][keys]
    y,x = np.mgrid[:64,:64].astype(np.float32).reshape(2,-1)
    x,y = (x-31.5)/2,(y-31.5)/2
    if mail:
        keep = (y<6.3)&(abs(x)<14.25)&(y>-14.25)
    else:
        keep = (abs(x)<14.25)&(y<12)&((y>-7.4)|((x<-6)&(y>-11)))
    x,y = x[keep],y[keep]
    dx,dy,kx,ky = poses.T[:,:,None]
    u,v = (x-dx)/kx+15.5,(y-dy)/ky+15.5
    v = v + (np.arange(len(keys),dtype=np.float32)*36+2)[:,None]
    refs = np.pad(refs,((0,0),(2,2),(0,0),(0,0)),constant_values=33)
    ref = cv.remap(refs.reshape(-1,32,3),u,v,cv.INTER_CUBIC,
                   borderMode=cv.BORDER_CONSTANT,borderValue=(33,33,33)).astype(np.float32)
    # Avoid wrapping one candidate's pixels into the next.
    ref[abs((y-dy)/ky)>16] = 33
    query = pic.reshape(-1,3)[keep].astype(np.float32)
    if contenders:
        # A close rigid runner-up must actually be in the flexible fit.
        names = icon_index()[0]
        by_name = {names[k]:r for k,r in zip(keys,ref)}
        first = contenders[0]
        if first not in by_name or any(n not in by_name or
                not distinct_pixels(query,by_name[first],by_name[n]) for n in contenders[1:]):
            return {}
    def normalize(a):
        a = a-a.mean(axis=-2,keepdims=True)
        return a.reshape(-1,len(x)*3)
    r,t = normalize(ref),normalize(query)
    match = (r@t[0])/np.maximum(np.linalg.norm(r,axis=1)*np.linalg.norm(t),1)
    return ranked_icons(keys,match)


def aspect_check(tile,mail, *, proof=None, recover=True, contenders=()):
    """Verify the shortlist by fitting width and height independently.

    Align on luminance, then compare edges and RGB separately. A neutral
    silhouette alone cannot tell a recoloured variant from the original.
    """
    mode = cv.INTER_AREA if len(tile)>=64 else cv.INTER_LINEAR
    pic = cv.GaussianBlur(cv.resize(tile,(64,64),interpolation=mode),(3,3),.48)
    keys,poses = aspect_shortlist(pic,mail)
    refs = icon_index()[1][keys].reshape(-1,32,3)
    gray = cv.cvtColor(refs,cv.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray,(5,5),.64)
    sigma = .76 if mail else 1.18
    light = cv.cvtColor(pic,cv.COLOR_RGB2GRAY).astype(np.float32)
    image = cv.GaussianBlur(light,(7,7),sigma)
    y,x = icon_coordinates()
    tall = len(tile)>1.35*tile.shape[1]

    def interior(data):
        # Ignore the seams between adjacent reference images.
        return data.reshape(-1,32,32)[:,2:30,2:30].reshape(len(keys),-1)

    def derivatives(data):
        return cv.Sobel(data,-1,1,0,scale=.25),cv.Sobel(data,-1,0,1,scale=.25)

    def dot(a,b):
        return np.einsum('ij,ij->i',a,b)

    def cosine(a,b):
        return dot(a,b)/np.sqrt(np.maximum(dot(a,a)*dot(b,b),1))

    reference = interior(smooth)
    fields = cv.merge((image,*derivatives(image)))
    for step in range(7):
        dx,dy,kx,ky = poses.T[:,:,None]
        u,v = kx*x+dx,ky*y+dy
        visible = (abs(u)<14.45)&(abs(v)<14.45)
        if not step or tall:
            visible &= visible_art(u,v,mail,False,tall)
        elif mail:
            visible &= (v<6.45)|(u<-9)
        else:
            visible &= ((v>-7.1)|((u<-6)&(v>-11)))&(v<9.5)
        mask = visible.astype(np.float32)
        u,v = 2*u+31.5,2*v+31.5
        query,ix,iy = cv.split(cv.remap(fields,u,v,cv.INTER_LINEAR))
        ix *= mask
        iy *= mask
        count = mask.sum(1).clip(1)
        if step==6:
            break
        ref = (reference-(dot(reference,mask)/count)[:,None])*mask
        target = (query-(dot(query,mask)/count)[:,None])*mask
        gain = (dot(ref,target)/np.maximum(dot(ref,ref),1)).clip(.5,1.5)
        jac = np.stack((ix,iy,ix*x,iy*y),axis=1)
        hessian = jac@jac.transpose(0,2,1)
        rhs = jac@(ref*gain[:,None]-target)[:,:,None]
        hessian[:,range(4),range(4)] += 70
        # Penalize unequal scales on thin objects where only one dimension
        # is constrained. Solve the coupled system, not two independent fits.
        weight = .01*(hessian[:,2,2]+hessian[:,3,3])
        hessian[:,2,2] += weight
        hessian[:,3,3] += weight
        hessian[:,2,3] -= weight
        hessian[:,3,2] -= weight
        change = weight*(poses[:,2]-poses[:,3])
        rhs[:,2,0] -= change
        rhs[:,3,0] += change
        delta = np.linalg.solve(hessian,rhs)[:,:,0]
        poses += delta.clip([-.95,-.95,-.08,-.08],[.95,.95,.08,.08])
        poses[:,2:] = poses[:,2:].clip(*((.33,.81) if mail else (.55,1.18)))

    gx,gy = derivatives(smooth)
    edges = cosine(np.hstack((interior(gx)*mask,interior(gy)*mask)),
                   np.hstack((ix*kx,iy*ky)))
    rgb = cv.GaussianBlur(refs.astype(np.float32),(5,5),.64)
    rgb = rgb.reshape(-1,32,32,3)[:,2:30,2:30].reshape(len(keys),-1,3)
    sample = cv.remap(cv.GaussianBlur(pic.astype(np.float32),(7,7),sigma),u,v,cv.INTER_LINEAR)

    def colors(a,center):
        mean = np.einsum('ijk,ij->ik',a,mask)[:,None]/count[:,None,None] if center else 33
        return ((a-mean)*mask[:,:,None]).reshape(len(keys),-1)

    contrast = cosine(colors(rgb,True),colors(sample,True))
    colour = cosine(colors(rgb,False),colors(sample,False))
    blend = .50*contrast + .40*edges + .10*colour
    best = blend.argmax()
    agreement = (best==edges.argmax()==contrast.argmax() and
                 min(edges[best],contrast[best])>=.965)
    if proof is not None and blend[best]>.91:
        proof.update(projection_scores(pic,keys,poses,mail,contenders))
    if (mail and recover and proof and not agreement and best==contrast.argmax()
            and contrast[best]>=.965 and blend[best]-np.partition(blend,-2)[-2]>=.03):
        labels = rounded_aliases(int(keys[best]))
        if len(labels)==1 and icon_index()[0].count(labels[0])==1:
            projected = proof.get(labels[0],0)
            rival = max((v for n,v in proof.items() if n!=labels[0]),default=0)
            if projected>=.965 and projected-rival>=.03:
                # Match the effective blur in card pixels, including the
                # prefilter and about half a pixel of resampling. Convert to
                # reference pixels on each axis without moving the fit.
                blur = (sigma**2+.48**2+.5**2)**.5
                adjusted = np.empty_like(gray).reshape(-1,32,32)
                for dst,src,(_,_,sx,sy) in zip(adjusted,gray.reshape(-1,32,32),poses):
                    cv.GaussianBlur(src,(0,0),blur/(2*sx),dst,sigmaY=blur/(2*sy))
                gx,gy = derivatives(adjusted.reshape(-1,32))
                calibrated = cosine(np.hstack((interior(gx)*mask,interior(gy)*mask)),
                                    np.hstack((ix*kx,iy*ky)))
                revised = .50*contrast + .40*calibrated + .10*colour
                if (best==calibrated.argmax()==revised.argmax() and calibrated[best]>=.965
                        and revised[best]-np.partition(revised,-2)[-2]>=.03):
                    return ranked_icons(keys,revised),True
    return ranked_icons(keys,blend),agreement


def complete_small_cell(box, shape, panels):
    """Confirm an interior slot using the panel pitch and a shared edge."""
    x,y,w,h = box
    if not (48<=min(w,h)<60 and min(x,y,shape[1]-x-w,shape[0]-y-h)>1):
        return False
    for cells,unit in panels:
        if box not in cells or len(cells)<3:
            continue
        pitch = unit*74/76
        if min(abs(w-pitch),abs(w-2*pitch))>1.5 or min(abs(h-unit),abs(h-2*unit))>1.5:
            continue
        for a,b,c,d in cells:
            if ((a+c==x or x+w==a) and b==y and d==h or
                    (b+d==y or y+h==b) and a==x and c==w):
                return True
    return False


def identify_icon(tile, titled=False, mail=False, *, confirmed_counter=False, aligned=None,
                  complete_cell=False):
    standard = icon_scores(tile,titled)
    if aligned is None:
        aligned = registered_icons(tile,mail,titled)

    def winner(scores):
        if not scores:
            return '',0,0
        first = max(scores,key=scores.get)
        runner = max((value for name,value in scores.items() if name!=first),default=0)
        return first,scores[first],scores[first]-runner

    full,score,gap = winner(standard)
    detail,quality,margin = winner(aligned)
    # A close runner-up or disagreement between confident matches requires
    # a title or a user choice. Never break ties by catalogue ordering.
    required = max(.006,min(.03,3*(1-quality)))
    checked = {}
    if quality>=.965 and margin>=required and (score<.94 or full==detail):
        # A close rival can disappear from the fixed-aspect shortlist.
        # Recheck doubtful matches before giving an unlabelled item a price.
        if not titled and standard and (margin<.03 or (score<.94 and quality<.99)):
            proof = {}
            checked,_ = aspect_check(tile,mail,proof=proof,recover=False)
            other,fit,lead = winner(checked)
            _,match,_ = winner(proof)
            if ((fit>=.965 and (other!=detail or (lead<.006 and margin>=.03))) or
                    (proof and match<.85)):
                choices = [detail]
                for scores in (checked,aligned):
                    peak = max(scores.values(),default=0)
                    choices.extend(n for n in sorted(scores,key=scores.get,reverse=True)
                                   if scores[n]>=peak-.05 and n not in choices)
                return '',tuple(choices)
        return detail, ()
    if score>=.975 and gap>=.025 and quality<.90:
        return full, ()
    if full==detail and quality>=.935 and margin>=.03 and score>=.935 and gap>=.025:
        return full, ()
    if (not titled and not mail and (min(tile.shape[:2])>=60 or complete_cell) and score<.94
            and quality>=.965 and 0<margin<required):
        # A narrow rigid lead needs local evidence against every close rival.
        contenders = [detail]+[n for n,v in aligned.items() if n!=detail and quality-v<.03]
        if len(contenders)>1 and all(icon_index()[0].count(n)==1 for n in contenders):
            proof = {}
            fitted,agree = aspect_check(tile,False,proof=proof,contenders=contenders)
            candidate,fit,lead = winner(fitted)
            projected,match,gap = winner(proof)
            if (agree and detail==candidate==projected and min(fit,match)>=.985
                    and min(lead,gap)>=.03):
                return detail, ()
    if not titled and aligned and quality<.965 and (score<.94 or full==detail):
        proof = {}
        checked,agreement = aspect_check(tile,mail,proof=proof)
        candidate,fit,lead = winner(checked)
        if agreement and fit>=.965 and lead>=.03:
            # For an intact reduced cell, require the same unique winner
            # at fixed scale, with independent axes and on the visible tile.
            if complete_cell and not mail and detail==candidate and score<.94:
                projected,match,spread = winner(proof)
                if (projected==candidate and min(fit,match)>=.985 and min(lead,spread)>=.05
                        and icon_index()[0].count(candidate)==1):
                    return candidate, ()
            reliable_size = mail or min(tile.shape[:2])>=60 or (
                confirmed_counter() if callable(confirmed_counter) else confirmed_counter)
        else:
            reliable_size = False
        if reliable_size:
            if margin>=required and detail==candidate:
                return candidate, ()
            # A fixed aspect ratio may favour a different item. Only accept
            # the flexible fit when it also explains the whole visible tile.
            projected,match,gap = winner(proof)
            # In inventory a single scale can leave a close runner-up.
            # Keep the same winner and require a clear gain from fitting
            # both axes, confirmed independently on the whole visible tile.
            if (not mail and detail==candidate==projected and score<.94
                    and fit-quality>=.02 and min(fit,match)>=.975
                    and min(lead,gap)>=.05 and icon_index()[0].count(candidate)==1):
                return candidate, ()
            if (quality<.935 and score<.94 and projected==candidate and
                    match>=.965 and gap>=.03):
                return candidate, ()
        if mail and quality>=.9 and margin>=.05 and fit<.9:
            h,w = tile.shape[:2]
            # Wide and tall attachments can be letterboxed. Require the
            # same label in the original view and after removing the margins.
            for crop in (tile[h//4:h-h//4], tile[:,w//4:w-w//4]):
                retry,agree = aspect_check(cv.resize(crop,(w,h)),True)
                other,value,delta = winner(retry)
                if agree and value>=.965 and delta>=.05 and other==detail:
                    return detail, ()

    # Keep manual suggestions from each view. A strong tie in the
    # fitted view should not displace a useful alternative in the others.
    # This extra search can never assign a price by itself.
    suggestions = {}

    def include(scores,spread=.09):
        if not scores:
            return
        ranked = sorted(scores,key=scores.get,reverse=True)
        best = scores[ranked[0]]
        # Include every alias at the cutoff, even for groups larger than five.
        fifth = scores[ranked[min(len(ranked),5)-1]]
        threshold = max(.76,best-spread,min(fifth,best-.001))
        for name in ranked:
            if scores[name]<threshold:
                break
            suggestions[name] = max(suggestions.get(name,0),scores[name])

    include(aligned)
    include(standard,.09 if score>=quality-.09 else .015)
    if not titled and quality<.965:
        include(central_icon_scores(tile,mail))
    choices = sorted(suggestions,key=suggestions.get,reverse=True)
    if checked:
        # Preserve the first choice used by the one-pixel mail crop retry.
        suggestions.clear()
        include(checked,.05)
        choices.extend(n for n in sorted(suggestions,key=suggestions.get,reverse=True)
                       if n not in choices)
    return '', tuple(choices)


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


def gift_style(tile):
    """Propose an untitled gift. Require a second cue before assigning a price."""
    h,w = tile.shape[:2]
    if not (1.75<w/h<2.15 or .85<w/h<1.1):
        return
    centre = tile[h//4:3*h//4,w//4:3*w//4].astype(np.int16)
    red,green,blue = centre.transpose(2,0,1)
    if w<1.1*h:
        paper = (red>145)&(green>115)&(red>blue+15)
        tan = (red>green+6)&(green>blue+6)&(red>85)
        if paper[:h//5].mean()>.15 and tan.mean()>.35:
            return 'скромныйподарок'
    elif ((red>green+10)&(green>blue+8)).mean()>.40:
        return 'маленькийподарок'
    elif ((blue>red+12)&(green>red+9)).mean()>.35:
        return 'обычныйподарок'


def clock_score(tile,w,h):
    r,g,b = cv.resize(tile,(w,h)).astype(np.int16).transpose(2,0,1)
    ring = np.zeros((17,17),np.uint8)
    cv.circle(ring,(8,8),6,1,2)
    timer = (b>118)&(b>r+19)&(g>100)
    return cv.matchTemplate(timer[-24:,-24:].astype(np.uint8),ring,cv.TM_CCOEFF_NORMED).max()


def small_gift_title(tile,words,titles,*,clipped=False):
    """Corroborate the start of a damaged title with the box and its timer."""
    if not .88<tile.shape[1]/len(tile)<1.08 or clock_score(tile,148,152)<.45:
        return ''
    r,g,b = cv.resize(tile,(148,152)).astype(np.int16)[60:129,37:111].transpose(2,0,1)
    red = ((r>g+12)&(g>b+10)).mean()
    green = ((g>r+4)&(g>=b-3)).mean()
    if red>.25 and green<.05:
        key = 'огромныйподарок'
    elif green>.25 and red<.05:
        key = 'большойподарок'
    else:
        return ''
    if key.translate(titles.letters) in titles.extended:
        return ''
    label = titles.exact.get(key,'')
    if any(word.startswith(key[:5]) and len(word)>=10 for word in words):
        return label
    # A damaged initial can still leave the entire line legible. Require
    # the catalogue to independently select the same timed, coloured box.
    if label and not clipped:
        full = [word for word in words if len(word)==len(key)
                and sum(a!=b for a,b in zip(word,key))<=2]
        if full and titles.resolve(full,(label,))[0]==label:
            return label
    return ''


@lru_cache(maxsize=1)
def decimal_weight_shapes():
    # Single-digit gift counts above five weigh 1.2, 1.4, 1.6 or 1.8 kg.
    # Include all fractional digits as competitors, even impossible weights.
    shapes = []
    for fraction in '0123456789':
        ref = np.zeros((39,66),np.uint8)
        for c,left in (('1',4),(fraction,39)):
            points = [(left+round(x*2.6),6+round(y*2.5)) for x,y in MAIL_STROKES[c]]
            cv.polylines(ref,[np.array(points,np.int32)],False,230,2)
        cv.circle(ref,(30,31),1,230,-1)
        shapes.append(ref)
    return shapes


def confirms_gift_weight(tile,zoom,digit):
    """Require an independent decimal weight on the same timed gift."""
    band = tile[-round(68/zoom):,:round(123/zoom)].min(2)
    ink = cv.resize(band,None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
    matches = []
    for fraction,ref in enumerate(decimal_weight_shapes()):
        pattern = cv.GaussianBlur(ref,(15,15),zoom/2)
        score = cv.matchTemplate(ink[:,:94],pattern,cv.TM_CCOEFF_NORMED)
        _,value,_,point = cv.minMaxLoc(score)
        matches.append((value,fraction,point))
    matches.sort(reverse=True)
    value,fraction,(x,y) = matches[0]
    if value<.75 or value-matches[1][0]<.06 or 10+fraction!=2*digit:
        return False
    # Check for ink at the decimal baseline, a clear gap above it and
    # the unit to the right. A missing separator can mean ten times as much.
    return (ink[y+28:y+34,x+28:x+32].max()>85 and
            ink[y+5:y+22,x+24:x+34].max()<85 and
            ink[y+12:y+31,x+66:x+85].max()>95)


def small_gift_digit(tile,unit):
    """Single counter on a reduced timed gift. Never truncate a longer run."""
    if not 36<=unit<65:
        return
    band = tile[:round(.29*unit),-round(.55*unit):]
    zoom = 228/unit
    ink = cv.resize(band.min(2),None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
    ink = cv.GaussianBlur(ink,(5,5),1)
    if ink.shape[0]<40 or ink.shape[1]<96:
        return
    # The resampling blur grows with zoom. Compare at two nearby widths.
    result = None
    needs_weight = False
    for sigma in (.45*zoom,.55*zoom):
        refs = [cv.GaussianBlur(ref,(15,15),sigma) for ref in inventory_strokes()]
        def match(im,ref):
            return cv.matchTemplate(im,ref,cv.TM_CCOEFF_NORMED)
        _,score,_,(x,y) = cv.minMaxLoc(match(ink[:,-42:],refs[-1]))
        if score<.84 or not 9<=y<=23:
            return
        x += ink.shape[1]-42
        # The preceding digit cell must be plain, including thin leading ones.
        if ink[y:y+36,x-51:x-27].max()>85:
            return
        patch = ink[y-6:y+42,x-30:x+6]
        values = [match(patch,ref).max() for ref in refs[:-1]]
        values[5] = max(values[5],values.pop())
        digit = int(np.argmax(values))
        margin = values[digit]-sorted(values)[-2]
        if (not digit or values[digit]<.75 or margin<.04
                or (result and digit!=result)):
            return
        needs_weight |= values[digit]<.80 or margin<.08
        result = digit
    if needs_weight and (result<6 or not confirms_gift_weight(tile,zoom,result)):
        return
    return result


def timed_gift_shape(tile, gift):
    """Look for the pale blue timer ring and independent detail in the artwork."""
    w = 74 if gift=='скромныйподарок' else 148
    r,g,b = cv.resize(tile,(w,76)).astype(float).transpose(2,0,1)
    if clock_score(tile,w,76)<.40:
        return False
    if w==74:
        return ((r>150)&(g>120)&(b<r-16))[14:28,26:48].mean()>.28
    if gift=='обычныйподарок':
        def bow(r,g,b):
            return ((r>110)&(r>g+15)&(g>b+22))[7:30,40:90].sum()>8
        if bow(r,g,b):
            return True
        # The gold ribbon is only a few source pixels wide below 100% DPI.
        return len(tile)<76 and all(
            bow(*cv.resize(tile,(w,76),interpolation=mode).astype(float).transpose(2,0,1))
            for mode in (cv.INTER_CUBIC,cv.INTER_LANCZOS4))
    return ((r>g+10)&(g>b+10))[26:49,39:110].mean()>.78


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
        expected = int(kg)*5 + int(fraction)//2
        if counter and counter!=expected and len(str(counter))==len(str(expected)):
            # Both OCR engines can make the same mistake on the cleaned
            # weight strip. A complete, independently anchored counter is
            # stronger evidence than a conflicting decimal on that strip.
            if (raster_count(tile,unit)==counter or
                    scaled_inventory_count(tile,unit)==counter):
                continue
        return expected or None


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
        # A faint crossbar can disappear from the hard mask, leaving a
        # narrow 4. Do not overwrite OCR's 4 with 1 when the bar survives
        # in the original pixels of this glyph.
        light = band[top:bottom,run].min(2)
        middle = light[round(.55*height):round(.82*height)]
        crossbar = (len(run)>=.45*height and
                    (middle>95).sum(1).max()>=.86*len(run))
        ones.append(not crossbar and len(run) <= height*.61 and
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
    gaps = np.flatnonzero(np.diff(columns)>5)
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


def verify_mail_prefix(tile,qty):
    """A soft mask can join × to a leading digit and leave only a suffix."""
    h,w = tile.shape[:2]
    band = tile[round(h*.70):round(h*.96),round(w*.06):round(w*.97)]
    light = band.min(2)
    neutral = np.ptp(band,axis=2)<42
    soft = (light>95)&neutral
    rows,cols = np.where(soft)
    if not len(cols):
        return qty
    columns = np.unique(cols)
    gaps = np.flatnonzero(np.diff(columns)>1)
    if not len(gaps) or gaps[0]+1<=np.ptp(rows)+1:
        return qty
    # Verify the original stem reading, then require separate components
    # in the stronger ink and independent recognition of the whole run.
    if mail_digits(band,soft,None,stems_only=True)!=qty:
        return qty
    hard = (light>148)&neutral
    columns = np.flatnonzero(hard.any(0))
    runs = np.split(columns,np.flatnonzero(np.diff(columns)>1)+1)
    if len(runs)<=len(str(qty))+1 or len(runs[0])>np.ptp(rows)+1:
        return qty
    value = raster_digits(counter_pixels(tile,None),True)
    if (value and len(str(value))==len(runs)-1 and str(value).endswith(str(qty))
            and (value==mail_digits(band,hard,None,stems_only=True)
                 or value==scaled_mail_number(tile))):
        return value
    return qty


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
    img = counter_pixels(tile,None)
    scaled = native_count(tile,None) or raster_digits(img,True) or scaled_mail_number(tile) or counter_fallback(tile,None,img)
    if scaled:
        return scaled
    if mask.sum()<12 or not mask[:,-round(w*.18):].any():
        return
    rows,cols = np.where(mask)
    if np.ptp(rows)<h*.06:
        return
    compact = compact_mail_number(band)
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
        # A wrapped final row can contain a lone attachment. Require a
        # confirmed item one row above in the same column at the same scale.
        x,y,w,h = row[0]
        continuation = any(abs(x-l)<.08*w and .96*h<=y-t<=1.17*h and
                           abs(w-width)<.08*w and abs(h-height)<.08*h and qty
                           for (l,t,width,height),qty in mail.items())
        if len(row)!=len(regions) and not continuation and not any(
                .98*b[2]<=a[0]-b[0]<=1.17*b[2] for b,a in zip(row,row[1:])):
            continue
        readings = {(x,y,w,h):mail_count(im[y:y+h,x:x+w],digits) for x,y,w,h in row}
        if sum(bool(q) for q in readings.values())>=max(1,len(row)*.5):
            mail.update(readings)
    return mail


def wrapped_mail(im, boxes, digits, gray=None):
    """A regular mailbox can look like an inventory with missing outer columns."""
    regions = cards(im,gray)
    if len(regions)<=len(boxes) or not 4<=len(regions)<=100:
        return {}
    x,y,w,h = regions[0]
    if not .9<w/h<1.06 or not any(t>y+h for _,t,_,_ in regions):
        return {}
    # Require separate rectangular cells with gutters in both directions.
    for left,top,width,height in regions:
        if abs(width-w)>.05*w or abs(height-h)>.05*h:
            return {}
        for other,row,_,_ in regions:
            dx,dy = left-other,top-row
            if (abs(dy)<.1*h and 0<dx<=w) or (abs(dx)<.1*w and 0<dy<=h):
                return {}
    mail = attachment_row(im,regions,digits)
    if len(mail)!=len(regions) or sum(bool(q) for q in mail.values())<.8*len(regions):
        return {}
    for box,qty in mail.items():
        x,y,w,h = box
        if (w,h)==(74,76):
            continue
        # A fractional pitch can join the open top of 5 into a 9.
        # Require the complete width and agreement at native slot size.
        tile = im[y:y+h,x:x+w]
        normal = cv.resize(tile,(74,76),interpolation=cv.INTER_LINEAR)
        cols = np.where(normal[56:70].min(2)>100)[1]
        if not len(cols) or np.ptp(cols)<30 or abs(int(cols.max())-65)>3:
            continue
        value = mail_count(normal,digits)
        if not value or value==qty or abs(int(np.ptp(cols))-(6+9*len(str(value))))>3:
            continue
        if qty and len(str(qty))==len(str(value)):
            # Do not exchange two complete readings on OCR votes alone.
            # A 5 has an opening at the upper right where a 9 has a stem.
            old,new = str(qty),str(value)
            left = 66-9*len(new)
            if (old[0]!='9' or new[0]!='5' or old[1:]!=new[1:] or left<0
                    or normal[58:60,left+5:left+8].min(2).max()>100):
                continue
        if value==mail_count(cv.resize(tile,(74,76),interpolation=cv.INTER_CUBIC),digits):
            mail[box] = value
    return mail


def gift_ribbon(tile,hint):
    """Check a bow above a tall box and a narrow ribbon down its face."""
    if hint not in ('Огромный подарок','Большой подарок'):
        return False
    a = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA).astype(np.int16)
    r,g,b = a.transpose(2,0,1)
    ribbon = ((r>g)&(g>b+10)&(r>65) if hint=='Огромный подарок'
              else (g>r+5)&(g>=b-3)&(g>43))
    art = np.max(abs(a-np.median(a[4:10,8:66],axis=(0,1))),axis=2)>20
    stripe = ribbon[30:53,24:50].mean(1)
    return (art[29:54,20:54].mean()>.8 and art[10:25,12:26].mean()<.1
            and art[10:25,48:62].mean()<.1 and ribbon[15:27,26:48].sum()>20
            and np.mean((stripe>.05)&(stripe<.55))>.75)


def short_gift_shape(tile,hint):
    """Corroborate paper bags and low boxes without relying on colour alone."""
    a = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA).astype(np.int16)
    art = np.max(abs(a-np.median(a[4:10,8:66],axis=(0,1))),axis=2)>13
    centre = art[:,15:59]
    if hint=='Скромный подарок':
        # Irregular, tall folded paper sack with a warm opening.
        r,g,b = a[18:30,20:53].transpose(2,0,1)
        return (centre[10:15].mean()<.1 and centre[20:25].mean()>.4 and
                centre[36:50].mean()>.7 and ((r>95)&(r>g+12)&(g>b+15)).sum()>60)
    if hint not in ('Обычный подарок','Маленький подарок'):
        return False
    if centre[12:25].mean()>.1 or centre[50:55].mean()>.1 or centre[32:42].mean()<.5:
        return False
    # The blue parcel has a gold bow above the lid, the brown one a seam.
    r,g,b = a[23:32,23:51].transpose(2,0,1)
    if hint=='Обычный подарок':
        return ((r>g+6)&(g>b+12)&(r>65)).sum()>=3
    return centre[33:41,:5].mean()<.25 and centre[33:41,-5:].mean()<.25


def short_gift_set(im,hints):
    # A small bow can vanish during resampling. In a repeated run accept
    # only nearly identical artwork with the same colour hint. Exclude text.
    confirmed = {}
    pending = []
    for (x,y,w,h),hint in hints.items():
        tile = im[y:y+h,x:x+w]
        art = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA)[10:55,7:67]
        if short_gift_shape(tile,hint):
            confirmed.setdefault(hint,[]).append(art)
        else:
            pending.append((hint,art))
    return all(any(cv.absdiff(art,ref).mean()<3 for ref in confirmed.get(hint,()))
               for hint,art in pending)


def mail_gift_set(im,hints):
    """A mixed letter must not give an unrelated crate a gift price."""
    if len(hints)==1:
        (x,y,w,h),hint = next(iter(hints.items()))
        tile = im[y:y+h,x:x+w]
        if hint!='Большой подарок' or not gift_ribbon(tile,hint):
            return False
        # Without a second attachment, require both teal ribbons on
        # opposite faces of the pale box and the bow above the lid.
        a = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA).astype(np.int16)
        r,g,b = a.transpose(2,0,1)
        teal = (g>r+5)&(g>=b-3)&(g>43)
        def stripe(left,right):
            return teal[30:51,left:right].mean(0).max()>.8
        return (stripe(23,32) and stripe(47,55) and
                teal[17:26,30:43].sum()>15 and
                teal[30:51,32:46].mean()<.25 and
                60<a[30:48,32:46].mean()<140)
    kinds = set(hints.values())
    if None in kinds or len(kinds)<2:
        return False
    if kinds=={'Обычный подарок','Маленький подарок','Скромный подарок'}:
        return short_gift_set(im,hints)
    tall = {'Огромный подарок','Большой подарок'}
    if not kinds & tall:
        return False
    if len(hints)==2:
        return all(gift_ribbon(im[y:y+h,x:x+w],hint)
                   for (x,y,w,h),hint in hints.items())
    if len(kinds)<3:
        return False
    # An unlabelled attachment should never inherit a gift identity
    # from colours elsewhere in the row. Check each tall box independently.
    for (x,y,w,h),hint in hints.items():
        if hint not in tall:
            continue
        tile = im[y:y+h,x:x+w]
        if gift_ribbon(tile,hint):
            continue
        a = cv.resize(tile,(74,76),interpolation=cv.INTER_AREA)
        bg = np.median(a[4:10,8:66],axis=(0,1))
        art = np.max(abs(a-bg),axis=2)>20
        if art[21:55,24:50].mean()<.9 or art[12:50,:14].mean()>.1 or art[12:50,60:].mean()>.1:
            return False
    return True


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


def retry_card_title(tile, api, titles, clipped):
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
        if len(key)>=6 and (label:=titles.full(key,clipped)):
            return label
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
    # A titled card can have a pale line and bright artwork halfway down.
    # In that case require actual counter evidence for a second stack.
    if .88<w/h<1.08 and w>=90:
        rule = im[y+round(h*.135):y+round(h*.18),x+w//12:x+w-w//12]
        if ((rule.min(2)>90)&(np.ptp(rule,axis=2)<25)).mean(1).max()>.8:
            if not raster_count(second,slot):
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


class TitleIndex:
    """Keep OCR text separate from names used for prices and saved samples."""
    # A mixed rus+eng reading is only a clue. Never fold these letters in
    # norm(), where two distinct inventory names could become one price.
    letters = str.maketrans('abcehkmoptxy0', 'авсенкмортхуо')

    def __init__(self, names):
        self.exact = {}
        self.visual = {}
        self.by_length = {}
        for name in names:
            key = norm(name)
            if not key:
                continue
            # A catalogue placeholder with empty quotes is a category, not
            # the complete name of every item whose title starts with it.
            label = '' if re.search('«\\s*»', name) else name
            for index, spelling in ((self.exact,key),(self.visual,key.translate(self.letters))):
                if index.setdefault(spelling,label) != label:
                    index[spelling] = ''
        for key in self.exact:
            self.by_length.setdefault(len(key), []).append(key)
        self.keys = sorted(self.visual)
        self.extended = {a for a,b in zip(self.keys,self.keys[1:]) if b.startswith(a)}

    def full(self, key, clipped):
        if len(key)<3 or (clipped and key.translate(self.letters) in self.extended):
            return ''
        return self.exact.get(key,'')

    def title_words(self, band, sparse, clipped=False):
        """A fragment from the whole tile cannot certify the end of a title."""
        exact = {w for w in band if self.full(w,clipped)}
        if len(exact)>1:
            return []
        def prefix(w):
            return w.translate(self.letters) in self.extended
        return [w for w in band if not prefix(w) or not any(
                    len(v)>len(w) and v.startswith(w) for v in band)] + [
                    w for w in sparse if not prefix(w) and (not exact or not self.full(w,clipped))]

    def resolve(self, words, candidates, clipped=False):
        words = self.title_words(words,(),clipped)
        for word in words:
            label = self.full(word,clipped)
            if label:
                return label, 'Название'
        # Require one completion across the whole catalogue (including custom
        # names) and independent icon support, even for a mixed alphabet.
        if candidates:
            matches = set()
            for word in words:
                if len(word)<6:
                    continue
                clue = word.translate(self.letters)
                pos = bisect_left(self.keys,clue)
                if pos==len(self.keys) or not self.keys[pos].startswith(clue):
                    continue
                if pos+1<len(self.keys) and self.keys[pos+1].startswith(clue):
                    continue
                key = self.keys[pos]
                label = self.visual[key]
                if (key==clue or len(clue)>=8) and label in candidates:
                    matches.add(label)
            if len(matches)==1:
                return matches.pop(), 'Название и иконка'
        for word in words:
            if len(word)<6:
                continue
            pool = (key for size in range(len(word)-2,len(word)+3)
                    for key in self.by_length.get(size,()))
            closest = difflib.get_close_matches(word,pool,n=2,cutoff=.86)
            if len(closest)!=1:
                continue
            key = closest[0]
            label = self.exact[key]
            # A length-limited fuzzy search cannot see a longer variant with
            # a missing year or suffix. Never infer a different model number.
            if (not label or key.translate(self.letters) in self.extended or
                    re.findall(r'\d+',key)!=re.findall(r'\d+',word)):
                continue
            if candidates and label not in candidates:
                continue
            if clipped and not candidates:
                continue
            return label, 'Похожее название'
        return '', 'Неизвестный предмет'


@lru_cache(maxsize=2)
def name_index(prices):
    names = NAMES + list(prices)
    return {norm(n):n for n in names if norm(n)}, TitleIndex(names)


def reading_order(boxes):
    """Keep row order stable when neighbouring borders round differently."""
    ordered = []
    top = None
    for box in sorted(boxes,key=lambda b:b[1]):
        if top is None or box[1]-top>max(4,round(min(box[2:])*.08)):
            top = box[1]
        ordered.append((top,box[0],box))
    return [box for _,_,box in sorted(ordered)]


def latin_title(engine, title, light, titles, candidates):
    """A second alphabet may confirm a complete model name, never a prefix."""
    if not any(re.search('[a-zA-Z]{2}',label) for label in candidates):
        return ''
    # A missing suffix can change the model even when every visible letter
    # is correct. Require clear space after the last glyph.
    if (light[:,-max(3,light.shape[1]//12):]>105).any():
        return ''
    previous = engine.GetVariableAsString('tessedit_char_whitelist')
    try:
        engine.SetVariable('tessedit_char_whitelist','')
        text = read(engine,np.repeat(title[:,:,None],3,axis=2))
    finally:
        engine.SetVariable('tessedit_char_whitelist',previous or '')
    key = norm(text).translate(titles.letters)
    label = titles.visual.get(key)
    if not label or label not in candidates or len(key)<6:
        return ''
    if not re.search('[a-zA-Z]{2}',label) or re.findall(r'\d+',text)!=re.findall(r'\d+',label):
        return ''
    if key in titles.extended and not (label.endswith(')') and text.endswith(')')):
        return ''
    return label


def confirmed_word_end(tile,api,titles,lines,words,candidates):
    """Verify an isolated prefix against the text row, not the entire artwork."""
    keys = {norm(line) for line in lines}
    possible = [k for k in keys if len(k)>=5 and k.translate(titles.letters) in titles.extended
                and titles.full(k,False) in candidates and sum(w.startswith(k) for w in words)>=2]
    if len(possible)!=1 or not hasattr(api,'GetTSVText'):
        return ''
    key = possible[0]
    h,w = tile.shape[:2]
    # Use the same border and zoom as text_image, and the actual word box.
    read(api,tile,PSM.SPARSE_TEXT)
    zoom = min(4,5000/max(h,w))
    boxes = [row.split('\t') for row in api.GetTSVText(0).splitlines()]
    matches = [r for r in boxes if len(r)==12 and r[0]=='5' and norm(r[-1])==key]
    if len(matches)!=1:
        return ''
    left,top,width,height = map(int,matches[0][6:10])
    x,y,right,bottom = [round((i-12)/zoom) for i in (left,top,left+width,top+height)]
    if not (0<=x<.12*w and .16*h<=y<bottom<=.31*h and bottom-y>=5 and right<.8*w):
        return ''
    tail = tile[y:bottom,right+1:]
    if ((tail.min(2)>130)&(np.ptp(tail,axis=2)<16)).any():
        return ''
    return titles.full(key,False)


def read_card_title(tile,api,titles,catalog,unit,titled,clipped_title):
    h,w = tile.shape[:2]
    title = None
    sparse = read(api, tile, PSM.SPARSE_TEXT).splitlines()
    lines = []
    clipped = False
    light = None
    if h >= 90 or h>unit*1.65 or clipped_title:
        # Lift neutral title text off the item artwork beneath it.
        title_height = unit*2 if clipped_title else h
        band = tile[round(title_height*.165):round(title_height*.31)]
        light = band.min(axis=2).astype(np.int16)
        clipped = (light[:,-max(2,round(.04*w)):] > 155).any()
        cutoff = 105 if titled and unit<65 else 145
        title = np.clip((light-cutoff)*3+110,0,255).astype(np.uint8)
        lines.insert(0,read(api,np.repeat(title[:,:,None],3,axis=2)))
        if norm(lines[0]) not in catalog or norm(lines[0]).translate(titles.letters) in titles.extended:
            lines.append(read(api, tile[round(h*.15):round(h*.32)]))
    def keys(rows):
        return [norm(line) if norm(line) in catalog else norm(COUNT.sub('',line))
                for line in rows]
    band_words = keys(lines)
    if len({w for w in band_words if titles.full(w,clipped)})>1:
        return '', 'Название', sparse, [], True, light, title
    words = titles.title_words(band_words,keys(sparse),clipped)
    name = next((label for s in words if (label:=titles.full(s,clipped))), '')
    method = 'Название'
    if not name and (h >= 90 or h>unit*1.65):
        name = retry_card_title(tile, api, titles, clipped)
    if not name and titled and light is not None and unit>=65 and np.percentile(light,95)<200:
        # Dim, enlarged cards can have the same low contrast as
        # reduced ones. Only accept an exact, unambiguous title.
        faint = np.clip((light-105)*3+110,0,255).astype(np.uint8)
        key = norm(read(api,np.repeat(faint[:,:,None],3,axis=2)))
        if len(key)>=6:
            name = titles.full(key,clipped or (light[:,-max(2,w//25):]>105).any())
            if name:
                method = 'Название'
    return name,method,sparse,words,clipped,light,title


def scan(image, prices, samples, single=False, grid=None):
    im = np.asarray(image if image.mode=='RGB' else image.convert('RGB'))
    if min(im.shape[:2]) < 14:
        return []
    catalog, titles = name_index(tuple(prices))
    regions = None
    gray = None if single or grid else cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    panels = [] if gray is None else list(inventory_panels(im,gray))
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
        boxes = grid_boxes(im,gray=gray)
        if boxes is None:
            regions = cards(im,gray)
            boxes = find_saved(im, samples, regions.copy(),gray)
    if not boxes:
        boxes = [(0, 0, image.width, image.height)]
    result = []
    with ocr_engines() as (api,digits):
        digits.SetVariable('tessedit_char_whitelist', '0123456789xX')
        mail = {}
        hints = {}
        if len(panels)==1:
            mail = wrapped_mail(im,boxes,digits,gray)
            if mail:
                panels,units,boxes = [],{},list(mail)
        elif not grid and not single and not panels:
            if regions is None:
                regions = cards(im,gray)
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
        gift_set = mail_gift_set(im,hints)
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
            name = similar(tile, samples) or aligned_sample(tile, samples) or ''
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
            if not mail and w>=90 and .88<w/h<1.08 and unit>.75*h:
                # A panel consisting entirely of 2x2 cards can look like a
                # 1x1 grid. Confirm the inferred half-pitch from the neutral
                # category divider or a complete counter at the smaller scale.
                rule = tile[round(h*.135):round(h*.18),w//12:-w//12]
                bright = rule.min(2)>90
                if bright.mean(1).max()>.8 and (not panels or
                        (bright & (np.ptp(rule,axis=2)<25)).mean(1).max()>.8 or
                        raster_count(tile,h/2)):
                    unit = h/2
            hint = hints.get(box)
            if mail and hint and name and norm(name) in GIFT_NAMES and norm(name)!=norm(hint):
                # Similar dark backgrounds alone must not transfer a different gift's price.
                if not any(n == name and np.mean(np.abs(signature(tile)-saved)) < 3
                           for n,_,saved,_ in samples):
                    name = ''
            clipped_title = (bool(panels) and y+h==len(im)
                             and 1.3*unit<h<=1.65*unit and w>unit*1.5)
            titled = (h>unit*1.65 and w>unit*1.5) or clipped_title
            # Resolve visual evidence in this box first. Mail segmentation
            # already tested the lower counters to distinguish rows from UI.
            title_read = not name and titled and not mail
            lines = None
            if title_read:
                name,method,lines,words,clipped,light,title = read_card_title(
                    tile,api,titles,catalog,unit,titled,clipped_title)
            icon = None
            reading = None
            weak = []
            if not name:
                def confirm_small_counter():
                    nonlocal reading
                    reading = inventory_quantity(tile,digits,unit,bool(panels),weak)
                    value,durable = reading
                    return not durable and value is not None and value>=10 and native_count(tile,unit)==value
                mail_scores = registered_icons(tile,mail=True) if hint and gift_set else None
                icon = identify_icon(tile,titled and not mail,mail=bool(mail),
                                     confirmed_counter=confirm_small_counter,aligned=mail_scores,
                                     complete_cell=complete_small_cell(box,im.shape,panels))
            if not mail:
                qty,durability = reading or inventory_quantity(tile,digits,unit,bool(panels),weak)
            if not name and (mail or (qty and not titled)):
                if mail and not icon[0] and icon[1]:
                    # Rounding a small attachment to full pixels can stretch
                    # the sprite. Retry a one-pixel trim only when it restores
                    # the slot proportions and confirms the same first choice.
                    delta = h-w*76/74
                    if 1<abs(delta)<2.5:
                        corrected = tile[:-1] if delta>0 else tile[:,:-1]
                        retry = identify_icon(corrected,mail=True)
                        if retry[0]==icon[1][0]:
                            icon = retry
                if icon[0] and norm(icon[0]) not in GIFT_NAMES:
                    name,method = icon[0], 'Иконка'
                elif mail:
                    # Never resolve a strong catalogue tie using the overall
                    # colour of an unrelated attachment in the same letter.
                    use_hint = hint and (gift_set or hint==icon[0])
                    if use_hint and icon[1]:
                        use_hint = max(mail_scores.values(),default=0)<.99
                    if use_hint:
                        name,method = catalog[norm(hint)], 'Почта · вид подарка'
                    else:
                        candidates = icon[1]
                        if hint and hint not in candidates:
                            candidates += (hint,)
                        method = 'Неизвестный предмет'
            if mail:
                # Bind the row evidence by rectangle, never by item order.
                qty,durability = mail.get(box),False
                if name and qty:
                    qty = verify_mail_prefix(tile,qty)
            if not (mail or durability or name or titled):
                # Untitled timed cards need no full-tile OCR. The weight
                # is still checked below, just as for a saved sample.
                gift = gift_style(tile)
                if gift and timed_gift_shape(tile,gift):
                    name, method = catalog[gift], 'Вид подарка и таймер'
            if not mail and (not name or not qty):
                if not name and not title_read:
                    name,method,lines,words,clipped,light,title = read_card_title(
                        tile,api,titles,catalog,unit,titled,clipped_title)
                if not qty:
                    if lines is None:
                        lines = read(api,tile,PSM.SPARSE_TEXT).splitlines()
                    qty = number(' '.join(line for line in lines if norm(line) not in catalog))
                if not durability and not name and qty:
                    gift = gift_style(tile)
                    if gift:
                        checked = gift_quantity(tile,api,digits,counter=qty)
                    if gift and checked==qty:
                        name, method, candidates = catalog[gift], 'Цвет и вес подарка', ()
                if not name:
                    name,candidates = icon or identify_icon(tile,titled)
                    method = 'Иконка' if name else 'Неизвестный предмет'
                if not name:
                    name,method = titles.resolve(words,candidates,clipped)
                    if not name and titled and candidates and light is not None:
                        # A dark outline separates thin white letters from
                        # equally bright artwork. Require an exact title
                        # supported independently by the icon shortlist.
                        ink = light.astype(np.uint8)
                        size = 2*max(1,round(w/95))+1
                        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size))
                        outline = cv.subtract(ink,cv.erode(ink,kernel))
                        line = cv.resize(outline,(320,46),interpolation=cv.INTER_CUBIC)
                        key = norm(read(api,np.repeat(line[:,:,None],3,axis=2)))
                        label = titles.full(key,clipped)
                        if label and label in candidates:
                            name,method = label,'Название и иконка'
                    if not name and titled and not clipped and title is not None and candidates:
                        name = latin_title(digits,title,light,titles,candidates)
                        if name:
                            method = 'Название и иконка'
                    if not name and titled and not clipped and not clipped_title and candidates:
                        name = confirmed_word_end(tile,api,titles,lines,words,candidates)
                        if name:
                            method = 'Название и иконка'
                    if not name and titled and unit<65 and not clipped_title:
                        name = small_gift_title(tile,words,titles,clipped=clipped)
                        if name:
                            method = 'Название и таймер'
                    if name:
                        candidates = ()
            if method=='Иконка' and (variants:=denomination_choices(name)):
                candidates,name,method = variants,'','Проверь номинал'
            if method == 'Иконка' and norm(name) == 'огромныйподарок':
                r,g,b = tile.astype(float).transpose(2,0,1)
                if ((r>g*1.6)&(r>b*1.45)&(r>55)).mean() < .045:
                    candidates, name, method = (name,), '', 'Проверь подарок'
            if not mail and not durability and not clipped_title and norm(name) in GIFT_NAMES:
                checked = checked or gift_quantity(tile, api, digits, norm(name) in {'большойподарок', 'огромныйподарок'}, counter=qty)
                if not qty and not checked and unit<65 and titled:
                    # Retry only after identifying a gift. Two resamplings
                    # must agree on a complete counter before using it.
                    resized = cv.resize(tile,(148,152),interpolation=cv.INTER_LINEAR)
                    retry = inventory_quantity(resized,digits,76,True)
                    if retry[0] and not retry[1]:
                        other = cv.resize(tile,(148,152),interpolation=cv.INTER_CUBIC)
                        if inventory_quantity(other,digits,76,True)==retry:
                            qty = retry[0]
                if not checked and not qty and unit<65:
                    if clock_score(tile,148 if w>unit*1.5 else 74,152 if titled else 76)>=.45:
                        qty = small_gift_digit(tile,unit)
                if not checked and qty in (None,4) and norm(name)=='скромныйподарок' and single_gift_counter(tile):
                    qty = 1
                    method += ' · По форме цифры'
                if checked and checked != qty:
                    qty = checked
                    method += ' · По весу'
            if name and not mail and not durability and unit>.75*h:
                # Only revisit a nonempty count inside a detected panel.
                if not qty:
                    qty = half_pitch_counter(tile)
                elif panels and norm(name) not in GIFT_NAMES:
                    qty = half_pitch_counter(tile,replacing=True) or qty
            if name and not mail and (not qty or durability):
                if not qty and 45<=unit<=68:
                    # Measure the pitch again from both sides of this box.
                    ux = w*76/(148 if w>1.5*unit else 74)
                    uy = h/(2 if h>1.5*unit else 1)
                    if max(abs(ux-unit),abs(uy-unit))<=2:
                        qty = native_count(tile,(ux+uy)/2,edges=True)
                verified = intact_stack_counter(tile,unit)
                if verified is not None:
                    qty,durability = verified
            # Final veto after sparse OCR: no later fallback can restore a conflict.
            if (weak and name and panels and not mail and not durability and not checked
                    and qty and norm(name) not in GIFT_NAMES):
                qty = complete_weak_count(tile,unit,qty,weak[0])
            if (name and not mail and not durability and not checked and qty and 0<qty<10
                    and possible_leading_digit(tile,unit,qty)):
                qty = None
            if durability:
                method += ' · Прочность'
            result.append(Stack(Image.fromarray(tile), name, qty, method, (x,y,w,h), candidates))
    return result
