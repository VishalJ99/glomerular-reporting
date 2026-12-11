"""Encode caller-owned biopsy labels in an existing probe schema's exact order.

Scientific encoding follows tools/glom_probes/v2/prepare.py: present=1,
absent=0, unknown=NaN, and inclusive None/Few/Some/Many/All bounds=0..4.
The virtual root is excluded. This command creates no labels or split choices.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

PRESENCE={'present':1.0,'absent':0.0,'unknown':np.nan}
BINS={'None':0,'Few':1,'Some':2,'Many':3,'All':4}
ROOT='Glomerular abnormality'
ANCHORS=('gs','g','cg_lm','cg_all','fsgs_bin','fsgs_frac')


def read_document(path):
    path=Path(path)
    if path.suffix.lower()=='.jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def label_rows(document):
    if isinstance(document,dict) and 'rows' in document:
        document=document['rows']
    elif isinstance(document,dict):
        document=[document]
    result=[]
    for row in document:
        labels=row.get('probe_labels',row)
        if 'labels' not in labels:
            raise ValueError('Expected fully encoded biopsy labels, not raw findings')
        result.append((row.get('report',row.get('biopsy',row.get('case_id'))),labels['labels']))
    return result


def encode(rows, records, schema, *, auxiliary=None):
    """Preserve manifest order and schema columns, including unknown/interval labels.

    Fully identified label rows join to manifest biopsy IDs. Unidentified matrix
    rows align positionally and must have exactly the same row count.
    Optional auxiliary arrays are numeric anchors[N,6] and clinical strata[N,M],
    already aligned to this manifest. No anchor values are derived from labels.
    """
    ids=[str(row['biopsy']) for row in rows]
    if not ids or len(set(ids))!=len(ids):
        raise ValueError('Expected nonempty unique manifest biopsy IDs')
    if any(row.get('split')=='test' for row in rows):
        raise ValueError('Test rows must not enter development training inputs')
    if any(identity is not None for identity,_ in records):
        if any(identity is None for identity,_ in records):
            raise ValueError('Cannot mix identified and positional label rows')
        indexed={str(identity):labels for identity,labels in records}
        if len(indexed)!=len(records) or set(indexed)!=set(ids):
            raise ValueError('Label IDs must match manifest exactly without duplicates')
        labels=[indexed[identity] for identity in ids]
    else:
        if len(records)!=len(rows):
            raise ValueError('Positional labels must match manifest row count')
        labels=[record for _,record in records]
    keys=list(schema['keys']);nles=schema['n_lesions']
    if len(set(keys))!=len(keys) or ROOT in keys or not 0<=nles<=len(keys):
        raise ValueError('Probe schema must contain unique non-root keys')
    if any('|' in key for key in keys[:nles]) or any('|' not in key for key in keys[nles:]):
        raise ValueError('Schema must order lesions before attributes')
    expected=set(keys)
    if any(set(label)-{ROOT}!=expected for label in labels):
        raise ValueError('Non-root label keys must match the supplied probe schema exactly')
    try:
        presence=np.array([[PRESENCE[label[key]['presence']] for key in keys] for label in labels],np.float32)
        lo=np.array([[BINS[label[key]['amount'][0]] for key in keys] for label in labels],np.float32)
        hi=np.array([[BINS[label[key]['amount'][1]] for key in keys] for label in labels],np.float32)
    except (KeyError,TypeError,IndexError) as error:
        raise ValueError('Invalid presence or inclusive amount-bin interval') from error
    if (lo>hi).any():
        raise ValueError('Reversed inclusive amount interval')
    auxiliary={} if auxiliary is None else auxiliary
    anchors=np.asarray(auxiliary.get('anchors',np.full((len(rows),len(ANCHORS)),np.nan)),np.float32)
    if anchors.shape!=(len(rows),len(ANCHORS)):
        raise ValueError('Anchors must be [N,6] in gs/g/cg_lm/cg_all/fsgs_bin/fsgs_frac order')
    if tuple(schema.get('anchors',ANCHORS))!=ANCHORS:
        raise ValueError('Unexpected workbook anchor order')
    result={'presence':presence,'lo':lo,'hi':hi,'anchors':anchors}
    if 'strata' in auxiliary:
        strata=np.asarray(auxiliary['strata'],np.float32)
        if strata.ndim!=2 or len(strata)!=len(rows) or not np.isfinite(strata).all():
            raise ValueError('Strata must be a finite aligned [N,M] matrix')
        result['strata']=strata
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',required=True,type=Path,help='Mapping output JSON, matrix JSON, or label JSONL')
    parser.add_argument('--rows',required=True,type=Path,help='Caller manifest JSON(L), list or {rows:[...]}')
    parser.add_argument('--schema',required=True,type=Path,help='Existing weights/probe/schema.json')
    parser.add_argument('--auxiliary',type=Path,help='Aligned NPZ anchors and/or clinical strata')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(argv)
    rows=read_document(args.rows)
    if isinstance(rows,dict):rows=rows['rows']
    schema=read_document(args.schema)
    auxiliary={}
    if args.auxiliary:
        with np.load(args.auxiliary,allow_pickle=False) as source:
            auxiliary={key:source[key] for key in ('anchors','strata') if key in source}
    arrays=encode(rows,label_rows(read_document(args.labels)),schema,auxiliary=auxiliary)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'targets.npz',**arrays)
    (args.output/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    (args.output/'dev_cv_5fold.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
    hashes={label:hashlib.sha256(path.read_bytes()).hexdigest() for label,path in
            [('labels',args.labels),('rows',args.rows),('schema',args.schema)]}
    if args.auxiliary:hashes['auxiliary']=hashlib.sha256(args.auxiliary.read_bytes()).hexdigest()
    (args.output/'label_conversion.json').write_text(json.dumps({'n_rows':len(rows),'n_keys':len(schema['keys']),
                                                               'source_sha256':hashes,'presence_unknown':'NaN',
                                                               'amount_bins':BINS},indent=2)+'\n')


if __name__=='__main__':
    main()
