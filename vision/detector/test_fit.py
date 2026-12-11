import gzip,json,tempfile,unittest
from pathlib import Path
from .fit import validate_inputs

class FitContractTest(unittest.TestCase):
    def test_training_labels_cannot_include_audit_slide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'t.h5').touch();(root/'v.h5').touch()
            (root/'model_inputs.json').write_text(json.dumps({'train':['t'],'predict':['v']}))
            (root/'split.json').write_text(json.dumps({'slides':{'t':{'split':'train'},'v':{'split':'test'}}}))
            with gzip.open(root/'train_regions.json.gz','wt') as f:json.dump({'t':{'merged':{'rectangles':[[0,0,10,10]]}}},f)
            (root/'train_boxes.jsonl').write_text(json.dumps({'slide':'t','x':3,'y':3,'w':2,'h':2})+'\n')
            self.assertEqual(validate_inputs(root,root,root/'split.json')['training_annotations'],1)
            (root/'train_boxes.jsonl').write_text(json.dumps({'slide':'v','x':3,'y':3,'w':2,'h':2})+'\n')
            with self.assertRaises(ValueError):validate_inputs(root,root,root/'split.json')

if __name__=='__main__':unittest.main()
