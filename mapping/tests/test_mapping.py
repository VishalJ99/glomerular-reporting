"""Synthetic tests only: no archive reports, IDs, calls or scientific claims."""
import copy
import json
import unittest
from pathlib import Path
from mapping import map_reports, targets
from mapping import resolve_contradictions as c
from mapping.pipeline import run, resolve_findings

ROOT = Path(__file__).resolve().parents[2]

class MappingTests(unittest.TestCase):
    def test_frozen_inventory(self):
        onto = json.loads((ROOT / 'ontology/ontology_freeze_v1.json').read_text())
        self.assertEqual(len(onto['lesions']), 75)
        self.assertEqual(sum(len(l['attributes']) for l in onto['lesions']), 66)
        self.assertEqual(sum(len(a['values']) for l in onto['lesions'] for a in l['attributes']), 160)
        names = {l['name'] for l in onto['lesions']}
        self.assertTrue(all(p['parent'] in names for l in onto['lesions'] for p in l['parents']))
        self.assertNotIn('{{', map_reports.compose(onto))

    def test_scale_filter(self):
        onto = {'lesions': [{'name': 'Scar', 'attributes': [{'name': 'severity', 'type': 'ordinal', 'values': [{'value': 'mild'}]}]}]}
        out = {'findings': [{'lesion': 'Scar', 'presence': 'present', 'statement_ids': ['F1'], 'why': 'synthetic', 'attributes': [
            {'attribute': 'severity (ordinal)', 'value': 'mild'}, {'attribute': 'severity', 'value': 'invalid'}]}]}
        off = map_reports.on_scale(onto, out)
        self.assertEqual(out['findings'][0]['attributes'], [{'attribute': 'severity', 'value': 'mild'}])
        self.assertEqual(off[0]['value'], 'invalid')

    def test_silence_and_unknown_subtypes(self):
        onto = c.tiny_onto()
        finding = {'statement_ids': ['F1'], 'lesion': 'Scar', 'presence': 'present', 'attributes': [], 'why': 'synthetic'}
        result = targets.build(onto, {}, [finding], [dict(targets.ALL)], {'D1': 'all'}, ['synthetic finding'])
        by = {f['lesion']: f for f in result['findings']}
        self.assertEqual(by['Root']['presence'], 'present')
        self.assertNotIn('Global scar', by)
        self.assertEqual(by['Other']['from'], 'not mentioned')
        self.assertFalse(by['Scar']['values'])
        empty = targets.build(onto, {}, [], [dict(targets.ALL)], {}, ['No glomeruli identified.'])
        self.assertEqual(empty['findings'], [])

    def test_resolver_keep_replace_drop(self):
        onto = c.tiny_onto()
        old = {'statement_ids': ['F1'], 'lesion': 'Scar', 'presence': 'present', 'attributes': [], 'why': 'synthetic'}
        mapped = {'findings': [old], 'unplaced': []}
        item = {'source': 'unlisted', 'statement_ids': ['F1'], 'item': old}
        answer = {'finding': {'lesion': 'Other', 'presence': 'present', 'attributes': []}, 'reason': 'synthetic', 'decision': 'fits', 'original': 'keep'}
        out, _, _ = resolve_findings(onto, mapped, [(item, answer)])
        self.assertEqual([f['lesion'] for f in out['findings']], ['Scar', 'Other'])
        answer['original'] = 'replace'
        self.assertEqual(resolve_findings(onto, mapped, [(item, answer)])[0]['findings'][0]['lesion'], 'Other')
        answer.update(finding=None, decision='not a glomerular lesion')
        self.assertFalse(resolve_findings(onto, mapped, [(item, answer)])[0]['findings'])

    def test_raw_to_targets_replay(self):
        # Completely invented short text; deliberately excludes IF from labels.
        report = 'Microscopic Description: The biopsy contains 4 glomeruli in total. All 4 glomeruli show global glomerulosclerosis. Immunofluorescence: deposits are present.'
        lesion = 'Global glomerulosclerosis'
        finding = {'statement_ids': ['F1'], 'lesion': lesion, 'lesion_words': 'global glomerulosclerosis', 'presence': 'present', 'attributes': [], 'why': 'Synthetic replay fixture.'}
        answers = {
            'sections': [{'cuts': [{'section': 'Microscopic Description', 'starts_with': 'Microscopic Description: The biopsy contains 4 glomeruli in total.'}]}],
            'parts': [{'cuts': [{'part': 'glomeruli', 'starts_with': 'Microscopic Description: The biopsy contains 4 glomeruli in total.'}, {'part': 'immunofluorescence', 'starts_with': 'Immunofluorescence: deposits are present.'}]}],
            'statements': [{'findings': [{'id': 'F1', 'evidence': ['The biopsy contains 4 glomeruli in total. All 4 glomeruli show global glomerulosclerosis.']}]}],
            'mapper': [{'findings': [finding], 'unplaced': []}],
            'groups': [{'groups': [{**targets.ALL, 'size': 4}], 'findings': [{'finding': 'D1', 'group': 'all'}]}],
        }
        seen = []
        def call(stage, system, user, schema):
            seen.append(stage)
            if stage == 'statements':
                self.assertNotIn('deposits', user)
            return copy.deepcopy(answers[stage].pop(0))
        result = run(report, call)
        self.assertEqual(seen, ['sections', 'parts', 'statements', 'mapper', 'groups'])
        self.assertEqual(result['targets']['inconsistent'], 0)
        direct = next(f for f in result['targets']['findings'] if f['lesion'] == lesion)
        self.assertEqual(direct['presence'], 'present')
        self.assertEqual(direct['values'], [])
        self.assertEqual(result['probe_labels']['N'], 4)
        self.assertEqual(len(result['probe_labels']['labels']), 235)
        self.assertEqual(result['probe_labels']['labels'][lesion]['amount'], ['All', 'All'])

    def test_nonverbatim_evidence_rejected(self):
        responses = iter([
            {'cuts': [{'section': 'Microscopic Description', 'starts_with': 'Microscopic Description: No glomeruli seen.'}]},
            {'cuts': [{'part': 'specimen', 'starts_with': 'Microscopic Description: No glomeruli seen.'}]},
            {'findings': [{'id': 'F1', 'evidence': ['Invented unsupported evidence.']}]},
        ])
        with self.assertRaisesRegex(ValueError, 'not verbatim'):
            run('Microscopic Description: No glomeruli seen.', lambda *args: next(responses))

if __name__ == '__main__':
    unittest.main()

class LocalAdapterTests(unittest.TestCase):
    def test_local_adapter_request_and_parse(self):
        import os
        from unittest.mock import patch
        from mapping.local_backend import call
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b'{"choices":[{"finish_reason":"stop","message":{"content":"{\\"ok\\": true}"}}]}'
        requests = []
        def local(request, timeout):
            requests.append(json.loads(request.data))
            return Response()
        with patch.dict(os.environ, {'MAPPING_LOCAL_URL': 'http://127.0.0.1:9000/v1', 'MAPPING_MODEL': 'synthetic-model'}), patch('mapping.local_backend.urlopen', local):
            self.assertEqual(call('mapper', 'system', 'synthetic user', {'type': 'object'}), {'ok': True})
        self.assertEqual(requests[0]['response_format']['type'], 'json_schema')
        self.assertEqual(requests[0]['model'], 'synthetic-model')

    def test_source_range_rule_suite(self):
        import contextlib, io
        from mapping.probe_labels import selftest
        output = io.StringIO()
        with contextlib.redirect_stdout(output): selftest()
        self.assertIn('selftest ok', output.getvalue())
