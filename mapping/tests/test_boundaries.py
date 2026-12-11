"""Unknown or duplicate boundaries must not let EM findings enter LM evidence."""
import unittest
from mapping.pipeline import extract_lm


class BoundaryFailures(unittest.TestCase):
    def test_sections_and_methods_reject_missing_and_duplicate_markers(self):
        report = 'Microscopic Description: Synthetic LM. Electron microscopy: Synthetic EM.'
        first = 'Microscopic Description:'
        for stage in ('sections', 'parts'):
            for marker in ('Unplaceable synthetic boundary', first):
                with self.subTest(stage=stage, marker=marker):
                    def call(current, system, user, schema):
                        if current == 'sections':
                            cuts = [{'section':'Microscopic Description','starts_with':first}]
                            if stage == current:
                                cuts.append({'section':'Addendum Comment','starts_with':marker})
                        else:
                            cuts = [{'part':'glomeruli','starts_with':first}]
                            cuts.append({'part':'electron_microscopy', 'starts_with':
                                         marker if stage == current else 'Electron microscopy:'})
                        return {'cuts':cuts}
                    with self.assertRaisesRegex(ValueError, 'boundary could not be placed uniquely'):
                        extract_lm(report, call, [])


if __name__ == '__main__':
    unittest.main()
