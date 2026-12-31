"""A title may disambiguate shared sprites only when its evidence is unique."""
import unittest

from recognition import TitleIndex, number


class TitleTest(unittest.TestCase):
    def test_sparse_prefix_needs_a_complete_title_band(self):
        from recognition import norm
        for short,long in [('Сталь','Стальная пластина I'),
                           ('Стальная пластина I','Стальная пластина II'),
                           ('Старый кейс 2-го уровня','Старый кейс 2-го уровня 2024')]:
            index = TitleIndex([short,long])
            a,b = norm(short),norm(long)
            def resolve(band,sparse,clipped=False):
                words = index.title_words(band,sparse,clipped)
                return index.resolve(words,(short,long),clipped)[0]
            with self.subTest(short=short):
                self.assertEqual(resolve([a],[]),short)
                self.assertEqual(resolve([b],[a]),long)
                self.assertFalse(resolve([],[a]))
                self.assertFalse(resolve([a],[a],True))
                self.assertFalse(resolve([a,b],[]))
                self.assertFalse(index.resolve([a,b],(short,long))[0])

    def test_short_shared_title_requires_blank_tail(self):
        from unittest.mock import Mock, patch
        import numpy as np
        from recognition import confirmed_word_end
        tile = np.full((120,118,3),35,np.uint8)
        names = ('Ловушка','Ловушка на зомби')
        titles = TitleIndex(names)
        api = Mock()
        api.GetTSVText.return_value = '5\t1\t1\t1\t1\t1\t32\t104\t176\t40\t90\tЛовушка'
        def check():
            with patch('recognition.read',return_value='Ловушка'):
                return confirmed_word_end(tile,api,titles,['Ловушка'],
                                          ['ловушкаа','ловушкар'],names)
        self.assertEqual(check(),names[0])
        tile[25:31,58:60] = 215
        self.assertFalse(check())

    def test_latin_retry_needs_complete_ending_and_restores_digit_mode(self):
        from unittest.mock import Mock, patch
        import numpy as np
        from recognition import latin_title
        name = 'Raven MK-12 (А)'
        titles = TitleIndex([name, 'Raven MK-12 AS-103S'])
        engine = Mock()
        engine.GetVariableAsString.return_value = '0123456789xX'
        strip = np.zeros((20,148), np.uint8)
        with patch('recognition.read',side_effect=['Raven MK-12 A','Raven MK-12 (A)','Raven MK-12 (A)']):
            self.assertFalse(latin_title(engine,strip,strip,titles,[name]))
            self.assertEqual(latin_title(engine,strip,strip,titles,[name]),name)
            self.assertFalse(latin_title(engine,strip,strip,titles,['Raven MK-12 AS-103S']))
            strip[:,-1] = 200
            self.assertFalse(latin_title(engine,strip,strip,titles,[name]))
        engine.SetVariable.assert_called_with('tessedit_char_whitelist','0123456789xX')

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
