"""Offline command-contract tests: expensive model commands are stubs, not inference."""
import importlib.util,json,tempfile,types,unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('biopsy_to_report',ROOT/'biopsy_to_report.py')
workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)

class ChainingTests(unittest.TestCase):
    def fixture(self, directory, raw=False):
        d=Path(directory);(d/'input.png').write_bytes(b'synthetic placeholder: not a clinical image')
        (d/'encoders.json').write_text('{}');models=d/'probe';models.mkdir()
        (models/'schema.json').write_text('{"keys":[]}');(models/'thresholds_original.npz').write_bytes(b'stub')
        for f in range(5):
            for s in range(3):
                for ext in ('.pt','.json'):(models/f'fold{f}-stain{s}{ext}').write_bytes(b'stub')
        (d/'licensed.pt').write_bytes(b'stub')
        (d/'stage1.pt').write_bytes(b'stub')
        if raw:
            mask={'rule':{'cell_px_l0':512},'checked_regions':[{'cells':[[0,0]]}]};(d/'mask.json').write_text(json.dumps(mask))
            document={'slides':[{'path':'input.png','stain':'PAS','tissue_mask':'mask.json'}]}
        else:document={'crops':[{'path':'input.png','stain':'PAS'}]}
        (d/'input.json').write_text(json.dumps(document))
        args=workflow.parser().parse_args(['--input',str(d/'input.json'),'--output',str(d/'out'),'--models-lock',str(d/'encoders.json'),'--probe-models',str(models),'--licensed-stage2',str(d/'licensed.pt'),'--stage1',str(d/'stage1.pt')])
        return args
    def stub(self, commands, empty=False, failed=None, capped=False):
        def run(cmd,**kwargs):
            commands.append(cmd);module=cmd[2]
            if failed==module:return types.SimpleNamespace(returncode=2)
            output=Path(cmd[cmd.index('--output')+1])
            if module=='vision.detect':
                document=json.loads(Path(cmd[cmd.index('--input')+1]).read_text())
                output.write_text(json.dumps({'slides':[{'path':s['path'],'stain':s['stain'],'boxes':[] if empty else [[0,0,10,10]]} for s in document['slides']]}))
            elif module=='reporting':output.write_text(json.dumps({'outputs':[{'paragraph':'Synthetic command-contract paragraph.','reached_token_cap':capped}]}))
            else:output.write_bytes(b'stub, not an actual numerical model output')
            return types.SimpleNamespace(returncode=0)
        return run
    def test_reviewed_crops_chain_and_schema(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'vision') as d:
            args=self.fixture(d);commands=[]
            result=workflow.execute(args,self.stub(commands))
            self.assertEqual([c[2] for c in commands],['vision.embed','vision.predict','reporting'])
            self.assertEqual(result['status'],'complete')
            self.assertEqual(commands[-1][commands[-1].index('--schema')+1],str(Path(d)/'probe/schema.json'))
            self.assertTrue((Path(d)/'out/report.txt').is_file())
            # Check every emitted option against the actual reader CLI source.
            import ast
            sources={'vision.embed':ROOT/'vision/embed.py','vision.predict':ROOT/'vision/predict.py','reporting':ROOT/'reporting/__main__.py'}
            for cmd in commands:
                tree=ast.parse(sources[cmd[2]].read_text())
                flags={a.value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' for a in n.args if isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--')}
                self.assertTrue({x for x in cmd[3:] if x.startswith('--')}<=flags)
    def test_raw_chain_and_zero_crop_stop(self):
        for empty in (False,True):
            with tempfile.TemporaryDirectory(dir=ROOT/'vision') as d:
                args=self.fixture(d,raw=True);commands=[]
                if empty:
                    with self.assertRaisesRegex(ValueError,'unevaluable'):workflow.execute(args,self.stub(commands,empty=True))
                    self.assertEqual([c[2] for c in commands],['vision.detect'])
                    self.assertFalse((Path(d)/'out/report.txt').exists())
                else:
                    result=workflow.execute(args,self.stub(commands));self.assertEqual(result['status'],'complete')
                    self.assertEqual(commands[0][2],'vision.detect')
                    self.assertEqual(commands[0][commands[0].index('--stage1')+1],str(Path(d)/'stage1.pt'))
                    import ast
                    tree=ast.parse((ROOT/'vision/detect.py').read_text())
                    flags={a.value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' for a in n.args if isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--')}
                    self.assertTrue({x for x in commands[0][3:] if x.startswith('--')}<=flags)
    def test_embed_failure_never_invokes_writer(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'vision') as d:
            args=self.fixture(d);commands=[]
            with self.assertRaisesRegex(RuntimeError,'embed failed'):workflow.execute(args,self.stub(commands,failed='vision.embed'))
            self.assertEqual(len(commands),1);self.assertFalse((Path(d)/'out/report.txt').exists())
    def test_nonempty_capped_draft_is_retained(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'vision') as d:
            args=self.fixture(d);commands=[]
            result=workflow.execute(args,self.stub(commands,capped=True))
            self.assertEqual(result['status'],'complete')
            self.assertTrue(result['writer_reached_token_cap'])
            self.assertTrue((Path(d)/'out/report.txt').is_file())
    def test_empty_and_invalid_boxes_rejected(self):
        with self.assertRaisesRegex(ValueError,'No crop'):workflow.normalize({},ROOT)
        with tempfile.TemporaryDirectory(dir=ROOT/'vision') as d:
            path=Path(d)/'synthetic.svs';path.write_bytes(b'placeholder')
            with self.assertRaisesRegex(ValueError,'Invalid level-zero'):
                workflow.normalize({'slides':[{'path':str(path),'stain':'PAS','boxes':[[1,2,0,3]]}]},Path(d))

if __name__=='__main__':unittest.main()
