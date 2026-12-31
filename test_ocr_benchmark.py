"""Check that the synthetic benchmark does not forgive drops, extras or reordering."""
from types import SimpleNamespace
import unittest

import numpy as np

from tools.ocr_benchmark import family_ids, reserve_families, partitions, scan_stats, score_scan


class BenchmarkTest(unittest.TestCase):
    def test_reserve_transitive_family_across_series(self):
        # A and B share a title, B and C share artwork.
        ids = ['z','b','a','d']
        names = ['Rune','«Rune»','Other','New']
        art = np.array([1,2,2,3])
        families = family_ids(ids,names,art)
        self.assertEqual(families,['a','a','a','d'])
        self.assertEqual(family_ids(ids[::-1],names[::-1],art[::-1]),families[::-1])
        used = set()
        self.assertEqual(reserve_families([0],families,used),[0])
        self.assertEqual(reserve_families([2,1,3],families,used),[3])

    def test_split_is_transitive(self):
        # Links by ID, normalized name, then identical pixels.
        result = partitions(['i','i','j','k'], ['A','B','«B»','C'], np.array([1,2,3,3]))
        self.assertEqual(len(set(result)),1)

    def evaluate(self, predictions):
        expected = [(0,'A',12,(0,0,50,50)), (1,'B',6,(50,0,50,50))]
        stacks = [SimpleNamespace(box=(x,0,50,50), name=n, qty=q, candidates=c, source='test')
                  for x,n,q,c in predictions]
        cards, extra = score_scan(stacks, expected)
        return scan_stats(dict(cards=cards,extra=len(extra),
                               extra_names=sum(bool(s.name) for s in extra),
                               extra_auto=sum(bool(s.name and s.qty) for s in extra)))

    def test_spatial_pairing_and_extras(self):
        a,b = (0,'A',12,()),(50,'B',6,())
        self.assertEqual(self.evaluate([a,b])['exact_scan'],1)
        for values in ([b], [b,a], [a,b,(100,'C',1,())], [(25,'A',12,()),b]):
            self.assertEqual(self.evaluate(values)['exact_scan'],0)
        self.assertEqual(self.evaluate([b])['joint'],1)
        self.assertEqual(self.evaluate([a,b,a])['extra_auto'],1)

    def test_choice_and_wrong_quantity_are_not_automatic_success(self):
        choice = (0,'',12,('A','B'))
        result = self.evaluate([choice,(50,'B',6,())])
        self.assertEqual((result['exact_scan'],result['assisted_scan']),(0,1))
        result = self.evaluate([choice,(50,'B',5,())])
        self.assertEqual((result['joint'],result['wrong_joint'],result['assisted_scan']),(0,1,0))
