import json
import numpy as np
import pytest
from .labels import encode,label_rows,main


def fixture():
    rows=[{'biopsy':'synthetic-a','split':'train','fold':0,'group':'one','scanner':'Philips'},
          {'biopsy':'synthetic-b','split':'validation','fold':1,'group':'two','scanner':'Leica'}]
    schema={'keys':['Synthetic z','Synthetic a','Synthetic a|severity|mild'],'n_lesions':2}
    record={'Glomerular abnormality':{'presence':'present','amount':['All','All']},
            'Synthetic a':{'presence':'unknown','amount':['None','All']},
            'Synthetic z':{'presence':'present','amount':['Few','Many']},
            'Synthetic a|severity|mild':{'presence':'absent','amount':['None','None']}}
    return rows,schema,record


def test_schema_order_root_unknown_interval_and_auxiliary():
    rows,schema,label=fixture()
    result=encode(rows,[('synthetic-b',label),('synthetic-a',label)],schema,
                  auxiliary={'anchors':np.zeros((2,6)),'strata':np.ones((2,2))})
    assert result['presence'].shape==(2,3) and result['presence'].dtype==np.float32
    np.testing.assert_equal(result['presence'][0],[1,np.nan,0])
    np.testing.assert_equal(result['lo'][0],[1,0,0])
    np.testing.assert_equal(result['hi'][0],[3,4,0])
    assert result['anchors'].shape==(2,6) and result['strata'].shape==(2,2)


def test_reader_matrix_json_to_training_npz(tmp_path):
    rows,schema,label=fixture()
    for name,obj in [('rows',{'rows':rows}),('schema',schema),('labels',{'rows':[{'labels':label},{'labels':label}]})]:
        (tmp_path/(name+'.json')).write_text(json.dumps(obj))
    main(['--labels',str(tmp_path/'labels.json'),'--rows',str(tmp_path/'rows.json'),
          '--schema',str(tmp_path/'schema.json'),'--output',str(tmp_path/'encoded')])
    with np.load(tmp_path/'encoded/targets.npz') as data:
        assert data['presence'].shape==(2,3) and np.isnan(data['anchors']).all()
    saved=json.loads((tmp_path/'encoded/dev_cv_5fold.json').read_text())
    assert saved['rows']==rows


def test_fail_mismatched_keys_and_heldout_rows():
    rows,schema,label=fixture()
    with pytest.raises(ValueError,match='keys must match'):
        encode(rows,[(None,{key:value for key,value in label.items() if key!='Synthetic z'})]*2,schema)
    rows[0]['split']='test'
    with pytest.raises(ValueError,match='Test rows'):
        encode(rows,[(None,label)]*2,schema)
