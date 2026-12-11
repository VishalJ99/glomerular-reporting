import json,tempfile,unittest
from pathlib import Path
from experiments.visual_benchmark.make_synthetic import create
from experiments.visual_benchmark.cli import benchmark
from experiments.visual_benchmark.payload import CachedPrefix

HERE=Path(__file__).resolve().parents[1]
class VisualTests(unittest.TestCase):
    def test_prefix_layouts_and_chunk_cover(self):
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            fixture=create(name)
            for recipe in ('sol','opus','neon','gemma','medgemma','qwen'):
                result=benchmark(fixture,recipe=recipe,chunk_max_crops=4)
                self.assertEqual(len(result['chunks']),3)
                self.assertEqual(sum(c['n_crops'] for c in result['chunks']),9)
                self.assertEqual(len(result['crop_map']),9)
                self.assertFalse(result['executed'])
                self.assertEqual(len(result['calls']),3)
    def test_direct_and_ontology_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            fixture=create(name)
            direct=benchmark(fixture,recipe='sol',chunk_max_crops=4,call=lambda body,meta:'Synthetic description.')
            self.assertEqual(direct['paragraph'].count('Synthetic description.'),3)
            self.assertIn('chunk 1/3',direct['paragraph'])
            def response(body,meta):
                self.assertEqual(json.loads(body)['max_tokens'],10240)
                return json.dumps({'reason':'Synthetic validation.','present':True,'probability':0.8,'amount_bin':'Few','affected_pct_est':12.5,'evidence_crops':[]})
            result=benchmark(fixture,recipe='gemma',arm='ontology',keys_path=Path(name)/'keys.json',chunk_max_crops=4,call=response)
            self.assertEqual(result['presence']['Global glomerulosclerosis']['probability'],0.8)
            self.assertEqual(result['presence']['Global glomerulosclerosis']['amount_bin'],'Few')
    def test_malformed_response_stops(self):
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            fixture=create(name)
            with self.assertRaises(ValueError):
                benchmark(fixture,arm='ontology',keys_path=Path(name)/'keys.json',call=lambda body,meta:'{}')

if __name__=='__main__':unittest.main()
