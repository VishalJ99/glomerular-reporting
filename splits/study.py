# Split v2 (V, 2026-12-05): a stratified, patient-grouped re-draw of train / validation / test and of the 5 probe CV folds, on the
# clinical criteria the clinical lead chose for the glomerulus-detection evaluation set (tools/glom_check/eval_criteria.json, design
# marginal_floors): total glomeruli, globally sclerosed fraction, segmental sclerosis and its type, Banff g, Banff cg, report diagnosis
# group; plus scanner and all-three-stain availability. All from structured sources (report workbook, slide index, diagnosis levels),
# never from our mapped labels, so the split does not depend on the ontology or the mapper. A missing value is its own level.
# Units: repeat-scan pairs (split.json "pairs") joined with patient groups (eval_set/patient_key.csv); a unit is never divided.
# The 125 pass-1 tuning reports (and their units) stay in train, as in make_split.py.
# Allocation: units go to test, then validation, by a greedy rarest-level-first fill against each split's share (0.1 / 0.1 of every
# level), then pairwise swaps that lower the imbalance; folds: tools/glom_probes/prepare.py stratify_groups on the 895 non-test reports.
# Same 995 reports as split.json (which is left as it is). Output (private): data/structured/pipeline_v2/split_v2.json,
# split_v2_balance.csv; methods paragraph and aggregate table: docs/methods_split_v2.md. Usage: python3 -I tools/discovery/make_split_v2.py
import json, collections, sys, hashlib, argparse
from pathlib import Path
import numpy as np, pandas as pd

parser = argparse.ArgumentParser(description="Study-faithful split v2 generator; input root is read-only")
parser.add_argument('--root', required=True, type=Path, help='Caller-owned source input tree with study-relative paths')
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--criteria', type=Path, default=Path(__file__).with_name('clinical_criteria.json'))
parser.add_argument('--with-labels', action='store_true')
args = parser.parse_args()
ROOT = args.root; P = ROOT/'data/structured/pipeline_v2'
OUTPUT = args.output; OUTPUT.mkdir(parents=True, exist_ok=True)
from experiments.probes.prepare import stratify_groups
CFG = json.load(open(args.criteria)); CR = CFG['designs']['marginal_floors']['criteria']
VARS = {v['name']: v for v in CFG['variables']}
SEED = 20261205; NA = 'not recorded'

old = json.load(open(P/'split.json')); reports = sorted(old['split'])
rep = pd.read_csv(ROOT/CFG['inputs']['reports'], low_memory=False)
rep = rep[rep.anon_biopsy_id.isin(reports)]
raw = rep.groupby('anon_biopsy_id').first()
missing = set(reports) - set(raw.index); assert not missing, f'{len(missing)} reports not in the workbook'


def norm(x):
    if pd.isna(x): return None
    s = str(x).strip().upper(); s = s[2:] if s.startswith('CG') else s
    try: return f'{float(s):g}'
    except ValueError: return s


def band(x, bands): return next(b['level'] for b in bands if 'upto' not in b or x < b['upto'] or (b.get('inclusive') and x == b['upto']))


levels = collections.defaultdict(dict)   # criterion -> biopsy -> list of levels
DX = {}   # diagnosis-level source files, read once
for c in CR:
    n = c['name']
    for b in reports:
        if c['kind'] == 'bands':
            x = pd.to_numeric(raw.at[b, c['column']], errors='coerce'); levels[n][b] = [NA] if pd.isna(x) else [band(x, c['bands'])]
        elif c['kind'] == 'fraction':
            k = pd.to_numeric(raw.at[b, c['count']], errors='coerce'); t = pd.to_numeric(raw.at[b, c['total']], errors='coerce')
            levels[n][b] = [NA] if pd.isna(k) or pd.isna(t) or t == 0 or k > t else [band(k/t, c['bands'])]
        elif c['kind'] == 'segmental':
            txt, typ = raw.at[b, c['count']], raw.at[b, c['type']]; k = pd.to_numeric(txt, errors='coerce')
            if pd.isna(txt) or (pd.isna(k) and str(txt).strip().lower() != 'yes'): levels[n][b] = [NA]
            elif k == 0: levels[n][b] = ['none']
            else:
                s = '' if pd.isna(typ) else str(typ).strip().upper()
                named = [m for m, keys in c['type_aliases'].items() if any(key in s for key in keys)] or ([] if s in ('', 'NOS', '0') else ['other'])
                levels[n][b] = ['present, named type' if named else 'present, type not specified']
        elif c['kind'] == 'score':
            v = VARS[n]; seen = set()
            for col in v['columns']:
                for x in rep.loc[rep.anon_biopsy_id == b, col].map(norm):
                    if x is not None: seen.add(x)
            levels[n][b] = [v['map'][next(iter(seen))]] if len(seen) == 1 and next(iter(seen)) in v['map'] else [NA]
        elif c['kind'] == 'flags':
            src = DX.setdefault(n, pd.read_csv(ROOT/c['source']).set_index(c['id_column'])) if n not in DX else DX[n]
            levels[n][b] =[g for g, col in c['groups'].items() if b in src.index and src.at[b, col] == 1] or [c['none_level']]
levels['scanner'] = {b: [str(raw.at[b, 'scanner'])] for b in reports}
sj = pd.read_csv(ROOT/CFG['inputs']['slide_join'], usecols=['anon_biopsy_id', 'stain_cat'], low_memory=False)
stains = sj.groupby('anon_biopsy_id').stain_cat.agg(set)
levels['three_stains'] = {b: ['all three' if set(CFG['stains']) <= stains.get(b, set()) else 'not all three'] for b in reports}
names = [(c, l) for c in levels for l in sorted({x for v in levels[c].values() for x in v})]
X = np.array([[1.0 if l in levels[c][b] else 0.0 for c, l in names] for b in reports])

# units: repeat pairs joined with patient groups (union-find)
parent = {b: b for b in reports}
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
for p in old['pairs']:
    p = [b for b in p if b in parent]
    for b in p[1:]: union(p[0], b)
pk = pd.read_csv(ROOT/'data/glom_sclerosis_check/eval_set/patient_key.csv', dtype=str)
for key, d in pk[pk.anon_biopsy_id.isin(reports) & pk.patient_key.notna()].groupby('patient_key'):
    ids = list(d.anon_biopsy_id)
    for b in ids[1:]: union(ids[0], b)
uid = {b: find(b) for b in reports}; U = sorted(set(uid.values())); ui = {u: i for i, u in enumerate(U)}
inv = np.array([ui[uid[b]] for b in reports]); Z = np.zeros((len(U), X.shape[1])); np.add.at(Z, inv, X)
size = Z[:, names.index(('scanner', 'Leica'))] + Z[:, names.index(('scanner', 'Philips'))] if ('scanner', 'Philips') in names else np.bincount(inv)
size = np.bincount(inv).astype(float)
tuning = set(json.load(open(P/'group_debate/group_debate_reports.json'))) | set(json.load(open(P/'pass1_real100/reports.json')))
forced = {ui[uid[b]] for b in reports if b in tuning}


def draw(pool, n, total, rng):
    """Units summing to n reports from pool, each level as close as possible to n/len(reports) of its total."""
    want = total*n/len(reports); w = 1/np.maximum(want, 1)
    obj = lambda c: float((((c - want)**2)*w).sum())
    chosen, c, k = [], np.zeros_like(want), 0
    left = np.array(sorted(pool)); tie = rng.random(len(left))
    while k < n:   # each step adds the unit that leaves the split closest to its share of every level
        ok = size[left] <= n - k
        cost = ((((c + Z[left] - want)**2)*w).sum(1)) + 1e-9*tie
        j = int(np.argmin(np.where(ok, cost, np.inf))); i = int(left[j])
        chosen.append(i); c += Z[i]; k += size[i]; left = np.delete(left, j); tie = np.delete(tie, j)
    assert k == n, f'could not fill {n} (got {k})'
    for _ in range(40):   # swaps of equal size that lower the imbalance
        best = None; base = obj(c); out = [i for i in pool if i not in set(chosen)]
        for a in chosen:
            for bb in rng.choice(out, min(200, len(out)), replace=False):
                if size[bb] != size[a]: continue
                s = obj(c - Z[a] + Z[bb])
                if s < base - 1e-12: best, base = (a, bb), s
        if not best: break
        a, bb = best; chosen.remove(a); chosen.append(bb); c += Z[bb] - Z[a]
    return set(chosen)


rng = np.random.default_rng(SEED); total = Z.sum(0); free = [i for i in range(len(U)) if i not in forced]
test = draw(free, old['counts']['test'], total, rng)
val = draw([i for i in free if i not in test], old['counts']['validation'], total, rng)
split_of_unit = {i: 'test' if i in test else 'validation' if i in val else 'train' for i in range(len(U))}
split = {b: split_of_unit[inv[j]] for j, b in enumerate(reports)}
dev = [j for j, b in enumerate(reports) if split[b] != 'test']
FA = X[dev]; fold_axes = [f'{c}: {l}' for c, l in names]
LABELS = P/'probe_labels_freeze_v1/labels.jsonl'   # folds also balance the supported targets (V, 2026-12-05), as the v1 folds did; the test split never uses labels
if '--with-labels' in sys.argv:
    lab = {json.loads(l)['report']: json.loads(l)['labels'] for l in open(LABELS)}
    keys = sorted({k for b in reports if split[b] != 'test' for k in lab[b]})
    Y = np.array([[1.0 if lab[reports[j]][k]['presence'] == 'present' else 0.0 for k in keys] for j in dev])
    keep = [i for i, k in enumerate(keys) if Y[:, i].sum() >= 20]   # supported: >= 20 positive dev biopsies (the paper's support rule)
    FA = np.c_[FA, Y[:, keep]]; fold_axes += [f'target: {keys[i]}' for i in keep]
hard = [k for k in range(FA.shape[1]) if FA[:, k].sum() >= 15]   # per-fold floor (prepare.py rule: max(3, total/5 - 1)) for axes with 15+ dev biopsies
fold_dev = stratify_groups(FA, inv[dev], nfold=5, seed=SEED, hard_columns=hard)
folds = {reports[j]: int(f) for j, f in zip(dev, fold_dev)}
if '--with-labels' in sys.argv:   # aggregate per-fold positives of every fold axis (clinical levels and targets)
    pd.DataFrame([{'axis': a, 'dev': int(FA[:, k].sum()), **{f'fold{f}': int(FA[fold_dev == f, k].sum()) for f in range(5)}} for k, a in enumerate(fold_axes)]
                 ).to_csv(OUTPUT/'split_v2_fold_axes.csv', index=False)

# checks
assert collections.Counter(split.values()) == collections.Counter(old['split'].values()), 'sizes differ from split.json'
assert all(split[b] == 'train' for b in tuning if b in split), 'a tuning report left train'
for u in range(len(U)):
    members = [reports[j] for j in np.flatnonzero(inv == u)]
    assert len({split[b] for b in members}) == 1 and len({folds.get(b, -1) for b in members}) == 1, 'a unit is divided'


def smd(p, q): v = (p*(1-p) + q*(1-q))/2; return 0.0 if v == 0 else (p - q)/np.sqrt(v)


rows = []; S = np.array([split[b] for b in reports]); F = np.array([folds.get(b, -1) for b in reports])
for k, (c, l) in enumerate(names):
    r = {'criterion': c, 'level': l, 'all': int(X[:, k].sum())}
    for s in ('train', 'validation', 'test'): r[s] = int(X[S == s, k].sum()); r[s+'_%'] = round(100*X[S == s, k].mean(), 1)
    for f in range(5): r[f'fold{f}'] = int(X[F == f, k].sum())
    r['smd_test_vs_dev'] = round(smd(X[S == 'test', k].mean(), X[S != 'test', k].mean()), 3)
    r['smd_val_vs_train'] = round(smd(X[S == 'validation', k].mean(), X[S == 'train', k].mean()), 3)
    rows.append(r)
bal = pd.DataFrame(rows); bal.to_csv(OUTPUT/'split_v2_balance.csv', index=False)
big = bal[bal['all'] >= 10]; worst = big.reindex(big.smd_test_vs_dev.abs().sort_values(ascending=False).index)
json.dump({'made': '2026-12-05', 'rule': 'stratified on the clinical criteria of the detection evaluation set + scanner + three-stain availability; '
           'repeat pairs and patient groups kept whole; the 125 pass-1 tuning reports in train; same 995 reports and sizes as split.json',
           'counts': dict(collections.Counter(split.values())), 'units': len(U), 'pairs': old['pairs'], 'criteria': [c for c, _ in dict.fromkeys(names)],
           'seed': SEED, 'split': split, 'folds': folds, 'folds_balance': 'clinical criteria + supported targets (probe_labels_freeze_v1)' if '--with-labels' in sys.argv else 'clinical criteria'}, open(OUTPUT/'split_v2.json', 'w'), indent=1)
stay = sum(1 for b in reports if split[b] == 'test' and old['split'][b] == 'test')
print(f"units {len(U)} | counts {dict(collections.Counter(split.values()))} | old test kept in test: {stay}/100")
print('max |SMD| test vs dev (levels with >= 10):', float(big.smd_test_vs_dev.abs().max()), '| val vs train:', float(big.smd_val_vs_train.abs().max()))
print('levels above 0.1 (test vs dev):', worst[worst.smd_test_vs_dev.abs() > 0.1][['criterion', 'level', 'all', 'test', 'smd_test_vs_dev']].to_string(index=False))
print('fold min positives per level (levels >= 10):', int(big[[f'fold{f}' for f in range(5)]].min(axis=1).min()))
print('split_v2.json sha1', hashlib.sha1((OUTPUT/'split_v2.json').read_bytes()).hexdigest()[:10])
