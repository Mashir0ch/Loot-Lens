"""New full-frame check, disjoint from the earlier standard and stretched scenes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from PIL import ImageFont
import ocr_benchmark as bench


def controls(data, font, *, square=False):
    pool = [i for i,k in enumerate(data.split) if k=='holdout']
    ordinary = sorted(pool,key=lambda i:bench.digest(f'screen-v1/{i}'))
    titles = sorted(ordinary,key=lambda i:len(data.aliases[i])==1)
    used = set()

    def keys(i):
        return (data.ids[i],bench.rec.norm(data.names[i]),data.icons[i].tobytes())

    for i in ordinary[:12*7]+titles[:12*3]:
        used.update(keys(i))
    batches = [('proportions-v1',8*13),('unseen-v1',12*16)]
    if square:
        batches.append(('square-v1',36))
    for seed,limit in batches:
        fresh = []
        for i in sorted(pool,key=lambda i:bench.digest(f'{seed}/{data.ids[i]}')):
            labels = keys(i)
            if used.isdisjoint(labels):
                fresh.append(i)
                used.update(labels)
                if len(fresh)==limit:
                    break
        assert len(fresh)==limit

    for serial in range(12):
        if square:
            ids = fresh[3*serial:3*serial+3]
            pic,gt = bench.scene(data,ids,'titles',serial+100,font)
            for scale,trim in ((.7,2),(.84,4)):
                yield bench.scan_variant(data,pic,gt,'titles',serial,scale,trim)
            continue
        for view,offset,count in [('mail',0,6),('inventory',6,7),('titles',13,3)]:
            ids = fresh[16*serial+offset:16*serial+offset+count]
            pic,gt = bench.scene(data,ids,view,serial+50,font,stretched=view!='titles' and serial%2==1)
            for scale,trim in ((.72,2),(.95,5),(1.375,1)):
                yield bench.scan_variant(data,pic,gt,view,serial,scale,trim)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',required=True)
    parser.add_argument('--source',type=Path,action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--square',action='store_true',help='Check separate reduced 2x2 scenes')
    args = parser.parse_args()
    bench.rec.cv.setNumThreads(1)
    data = bench.Catalogue(args.source)
    stats = Counter()
    with args.output.open('w',encoding='utf8') as out:
        for row in controls(data,ImageFont.truetype(args.font,12),square=args.square):
            print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
            stats.update(bench.scan_stats(row))
    print(dict(stats))
