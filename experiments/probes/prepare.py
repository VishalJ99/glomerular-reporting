from __future__ import annotations

import argparse

import hashlib

import io

import json

import os

from pathlib import Path

import re

import subprocess

import numpy as np

def assert_dev(rows, split):
    ids = [r['biopsy'] for r in rows]
    assert len(ids) == len(set(ids)), 'Duplicate dev biopsy'
    test = {b for b, s in split['split'].items() if s == 'test'}
    assert set(ids).isdisjoint(test), 'Heldout biopsy in dev input'
    assert all(split['split'].get(b) in ('train', 'validation') for b in ids)

def connected_groups(rows, pairs=()):
    """Transitive closure across patient IDs, repeat IDs and explicit scan pairs."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(i,j):
        a,b = find(i),find(j)
        if a != b: parent[max(a,b)] = min(a,b)
    seen = {}; lookup = {r['biopsy']:i for i,r in enumerate(rows)}
    for i,r in enumerate(rows):
        for key in ('patient_group','repeat_pair','workbook_patient'):
            v = r.get(key)
            if v is not None and str(v).strip() not in ('','nan','None'):
                token = (key,str(v))
                if token in seen: union(i,seen[token])
                seen[token] = i
        if str(r.get('repeat_pair')) in lookup: union(i, lookup[str(r['repeat_pair'])])
    for pair in pairs:
        present = [lookup[b] for b in pair if b in lookup]
        for i in present[1:]: union(present[0],i)
    return np.array([find(i) for i in range(len(rows))])

def assert_group_integrity(rows):
    for key in ('group','patient_group','repeat_pair','workbook_patient'):
        seen = {}
        for r in rows:
            v = r.get(key)
            if v is None or str(v) in ('','nan','None'): continue
            assert str(v) not in seen or seen[str(v)] == r['fold'], f'{key} leaks across folds'
            seen[str(v)] = r['fold']

def stratify_groups(axes, groups, nfold=5, seed=42, hard_columns=(), max_passes=35):
    """Rarest-label-first greedy grouped allocation, then pairwise swap polish.

    Supported targets have explicit lower-bound penalties; normalized squared
    discrepancy balances every reviewer axis and minimax discrepancy breaks ties.
    """
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups, return_inverse=True)
    z = np.zeros((inv.max()+1, axes.shape[1]),float)
    np.add.at(z,inv,axes)
    total=z.sum(0); desired=total/nfold
    floor=np.zeros(axes.shape[1]); floor[list(hard_columns)]=np.maximum(3,np.floor(total[list(hard_columns)]/nfold)-1)
    weights=1/np.maximum(desired,1)**2
    remaining=total.copy()
    available=np.ones(len(z),bool)
    tie_break=rng.random(len(z))
    counts=np.zeros((nfold,z.shape[1])); alloc=np.full(len(z),-1,int)
    def objective(c):
        delta=(c-desired)
        return float((delta**2*weights).sum()+200*(np.maximum(floor-c,0)**2).sum()+0.1*np.max(abs(delta)/np.maximum(desired,1)))
    for _ in range(len(z)):
        # Recompute the least-supported *remaining* label after each assignment.
        positive=np.flatnonzero(remaining>1e-8)
        if len(positive):
            rare=positive[np.argmin(remaining[positive])]
            candidates=np.flatnonzero(available & (z[:,rare]>0))
        else:candidates=np.flatnonzero(available)
        if not len(candidates):candidates=np.flatnonzero(available)
        i=int(candidates[np.lexsort((tie_break[candidates],-z[candidates].sum(1)))[0]])
        available[i]=False
        remaining-=z[i]
        costs=[]
        for f in range(nfold):
            c=counts.copy();c[f]+=z[i];costs.append(objective(c))
        f=int(np.argmin(np.array(costs)+rng.random(nfold)*1e-9));alloc[i]=f;counts[f]+=z[i]
    score=objective(counts)
    # Single-group moves and swaps preserve hard components, including scan pairs.
    for _ in range(max_passes):
        changed=False
        for i in rng.permutation(len(z)):
            f=alloc[i]; js=rng.choice(len(z),min(100,len(z)),replace=False)
            best=None; best_score=score
            for j in js:
                g=alloc[j]
                if f==g:continue
                c=counts.copy();d=z[j]-z[i];c[f]+=d;c[g]-=d
                s=objective(c)
                if s<best_score-1e-10:best=(j,c);best_score=s
            if best is not None:
                j,counts=best;alloc[i],alloc[j]=alloc[j],alloc[i];score=best_score;changed=True
        if not changed:break
    assert np.all(counts+1e-8>=floor), 'Supported target severe fold skew'
    return alloc[inv]

def make_inner_val_split(train_indices, inputs):
    """Return global train/validation indices using only supplied outer-train rows."""
    p=Path(inputs); rows=json.loads((p/'dev_cv_5fold.json').read_text())['rows']
    with np.load(p/'targets.npz') as t:
        y=t['presence'][train_indices]
        strata=t['strata'][train_indices] if 'strata' in t else None
    idx=np.asarray(train_indices,int)
    assert len(idx)==len(set(idx.tolist())) and len(idx)>=5
    selected=[rows[i] for i in idx]
    groups=np.array([r['group'] for r in selected])
    axes=np.c_[np.ones(len(idx)),np.nan_to_num(y==1),[r['scanner']=='Leica' for r in selected], [r['split']=='validation' for r in selected]]
    fold=stratify_groups(axes if strata is None else strata,groups,seed=1042,max_passes=3)
    train,val=idx[fold!=0],idx[fold==0]
    assert set(groups[fold!=0]).isdisjoint(groups[fold==0])
    return train,val
