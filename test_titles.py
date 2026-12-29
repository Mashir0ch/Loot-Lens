"""A title may disambiguate shared sprites only when its evidence is unique."""
import unittest

from recognition import TitleIndex, number


class TitleTest(unittest.TestCase):
    def test_clipped_suffix_and_year(self):
        short = 'Старый кейс 2-го уровня'
        marked = short + ' 2024'
        titles = TitleIndex([short, marked])
        for word in ('старыйкейс2гоуро', 'старыйкейс2гоурое', 'старыйкейс2гоуровня'):
            with self.subTest(word=word):
                self.assertFalse(titles.resolve([word], (short, marked), clipped=True)[0])
        self.assertEqual(titles.resolve(['старыйкейс2гоуровня2024'], (short, marked))[0], marked)
        self.assertEqual(titles.resolve(['старыйкейс2гоуровня'], (short, marked))[0], short)

    def test_empty_label_and_normalization_collision(self):
        names = ('Краска «»', 'Краска «Листья»', 'Часть MG3 #4', 'Часть MG-34')
        index = TitleIndex(names)
        self.assertFalse(index.resolve(['краска'], names)[0])
        self.assertFalse(index.resolve(['частьmg34'], names)[0])
        self.assertEqual(index.resolve(['краска', 'краскалистья'], names)[0], names[1])

    def test_mixed_alphabet_requires_unique_corroboration(self):
        names = ('Прицел MK-12', 'Прицел MK-14')
        index = TitleIndex(names)
        self.assertEqual(index.resolve(['прицелмк12'], names)[0], names[0])
        self.assertFalse(index.resolve(['прицелмк12'], (names[1],))[0])
        self.assertFalse(index.resolve(['прицелмк13'], names)[0])
        ambiguous = TitleIndex([*names, 'Прицел МК-12'])
        self.assertFalse(ambiguous.resolve(['пpицелмк12'], names)[0])

    def test_letter_in_place_of_a_zero_needs_icon_support(self):
        name = 'Брелок «Nag!bat0r»'
        index = TitleIndex([name])
        self.assertEqual(index.resolve(['брелокnagbator'], (name,))[0], name)
        self.assertFalse(index.resolve(['брелокnagbator'], ())[0])

    def test_truncated_prefix_includes_custom_names(self):
        name = 'Поврежденный комбинезон'
        self.assertEqual(TitleIndex([name]).resolve(['поврежденныйкомби'], (name,))[0], name)
        index = TitleIndex([name, name+' особый'])
        self.assertFalse(index.resolve(['поврежденныйкомби'], (name,))[0])

    def test_calibre_is_not_a_counter(self):
        for label in ('7.62x39 мм', '5,45х39', '9×39 мм', 'АК-12Х', 'X12A'):
            with self.subTest(label=label):
                self.assertIsNone(number(label))
        for label in ('12х', '×12', '× 12', '12 X', '9×39 мм 12x'):
            self.assertEqual(number(label), 12)
