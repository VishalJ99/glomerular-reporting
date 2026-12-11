"""Source-derived biopsy label conversion; ranges-2026-11-30."""
import collections,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
AMOUNTS = ['None', 'Few', 'Some', 'Many', 'All']
RULES = 'ranges-2026-11-30'
FULL = (0, len(AMOUNTS) - 1)
BINS = {'None': 'share = 0', 'Few': '0 < share <= 25%', 'Some': '25% < share < 50%', 'Many': '50% <= share < 100%', 'All': 'share = 100%'}
WORDS = {'occasional': 'Few', 'rare': 'Few', 'single': 'Few', 'isolated': 'Few', 'a few': 'Few', 'very focal': 'Few', 'a couple': 'Few', 'very focally': 'Few', 'some': 'Some', 'several': 'Some', 'focal': 'Some', 'scattered': 'Some', 'frequent': 'Some', 'many': 'Many', 'most': 'Many', 'numerous': 'Many', 'diffuse': 'Many', 'majority': 'Many', 'more than half': 'Many', '>50%': 'Many', 'all': 'All', 'every': 'All', 'each': 'All'}
LOWER = re.compile('^(?:at least|more than|over|greater than|>=?)\\s*(\\d+)$')
UPPER = re.compile('^(?:up to|at most|no more than|as many as|fewer than|less than|<=?)\\s*(\\d+)$')
CODE = ('not mentioned', 'inferred from the tree')
SEP = '|'

def bin_of(c, n):
    return 'None' if c <= 0 else 'Few' if 4 * c <= n else 'Some' if 2 * c < n else 'Many' if c < n else 'All'

def bin_idx(c, n):
    return AMOUNTS.index(bin_of(c, n))

def amount_str(a):
    return a[0] if a[0] == a[1] else a[0] + '-' + a[1]

def norm_word(w):
    return re.sub('\\s+', ' ', re.sub('[^a-z0-9%<> ]+', ' ', str(w).lower())).strip()

class Tree:
    """One report's group tree."""

    def __init__(self, groups):
        self.g = {x['id']: x for x in groups}
        tops = [x['id'] for x in groups if x['counted_in'] is None]
        self.top = tops[0] if tops else groups[0]['id'] if groups else None
        self.up = {i: [p for p in ([x['counted_in']] if x['counted_in'] else []) + list(x['inside'] or []) if p in self.g and p != i] for (i, x) in self.g.items()}
        self.apart = {(a, b) for (i, x) in self.g.items() for a in [i] for b in x['apart_from'] if b in self.g}
        self.apart |= {(b, a) for (a, b) in self.apart}
        (self._anc, self._size) = ({}, {})

    def anc(self, i, seen=()):
        if i not in self._anc:
            out = set()
            for p in self.up.get(i, []):
                if p not in seen and p != i:
                    out |= {p} | self.anc(p, seen + (i,))
            self._anc[i] = out
        return self._anc[i]

    def eff(self, i):
        """A group whose size word is 'all' is the group it is counted in."""
        seen = set()
        while i in self.g and i not in seen and (norm_word(self.g[i]['size']) == 'all') and (self.g[i]['counted_in'] in self.g):
            seen.add(i)
            i = self.g[i]['counted_in']
        return i

    def size(self, i, seen=()):
        i = self.eff(i)
        if i in self._size:
            return self._size[i]
        (x, n) = (self.g[i], None)
        if isinstance(x['size'], int) and (not isinstance(x['size'], bool)):
            n = max(0, x['size'])
        elif x['size'] is None and x['rest'] and (x['counted_in'] in self.g) and (i not in seen):
            pn = self.size(x['counted_in'], seen + (i,))
            ex = [self.size(a, seen + (i,)) for a in x['apart_from'] if a in self.g]
            if pn is not None and all((e is not None for e in ex)):
                n = max(0, pn - sum(ex))
        self._size[i] = n
        return n

    def count(self, i):
        """(n, bound): the exact size, or the N of "at least N" / "up to N" with its bound, or (None, None)."""
        n = self.size(i)
        if n is not None:
            return (n, None)
        x = self.g[self.eff(i)]['size']
        if isinstance(x, str):
            w = norm_word(x)
            for (rx, b) in ((LOWER, 'lower'), (UPPER, 'upper')):
                m = rx.match(w)
                if m:
                    return (int(m.group(1)), b)
        return (None, None)

    def word(self, i):
        x = self.g[self.eff(i)]
        return WORDS.get(norm_word(x['size'])) if isinstance(x['size'], str) else None

    def sub(self, a, b):
        return a == b or b in self.anc(a)

    def disjoint(self, a, b):
        return any(((x, y) in self.apart for x in {a} | self.anc(a) for y in {b} | self.anc(b)))

    def maximal(self, ids):
        s = set(ids)
        return sorted((a for a in s if not any((b != a and self.sub(a, b) for b in s))))

    def covers(self, ids, N):
        """The groups together are every glomerulus."""
        s = {self.eff(i) for i in ids if i is not None}
        if None in ids or self.top in s:
            return True
        sz = [self.size(g) for g in self.maximal(s)]
        return N is not None and all((x is not None for x in sz)) and (sum(sz) >= N)

    def upper(self, i, N):
        """The most glomeruli group i can hold: the size of the group it is counted in if stated, else N."""
        c = self.g[self.eff(i)]['counted_in']
        n = self.size(c) if c in self.g else None
        return n if n is not None else N

    def amount(self, ids, N):
        """(lo, hi, assumed_independent): the range of bin indexes for a key present on these groups (None = a finding with no group)."""
        s = {self.eff(i) for i in ids if i is not None}
        if self.top in s:
            return (4, 4, False)
        M = self.maximal(s)
        assumed = any((not self.disjoint(a, b) for (k, a) in enumerate(M) for b in M[k + 1:]))
        (clo, chi, words, counted) = (0, 0, [], None in ids)
        extra = [N] if None in ids else []
        for g in M:
            (n, b) = self.count(g)
            w = self.word(g)
            if n is not None and b is None:
                clo += n
                chi += n
            elif n is not None and b == 'lower':
                clo += n
                extra.append(self.upper(g, N))
            elif n is not None:
                chi += n
            elif w:
                words.append(AMOUNTS.index(w))
                continue
            else:
                extra.append(self.upper(g, N))
            counted = True
        wmax = max(words) if words else None
        if not counted:
            return (wmax, wmax, assumed)
        if N is None or any((x is None for x in extra)):
            (lo, hi) = (1, 4)
        else:
            (lo, hi) = (bin_idx(max(clo, 1), N), bin_idx(min(N, max(chi + sum(extra), 1)), N))
        if wmax is not None:
            (lo, hi) = (max(lo, wmax), max(hi, wmax))
        return (lo, max(lo, hi), assumed)

def onto_index(onto):
    return {'lesions': [l['name'] for l in onto['lesions']], 'values': {l['name']: [(a['name'], [v['value'] for v in a['values']]) for a in l['attributes'] if a['values']] for l in onto['lesions']}}

def shares_index(j):
    """score_shares.json -> ({(lesion, attribute): {value: (lo, hi, bound)}}, set of dropped keys). A value with no amount gives nothing."""
    sh = {}
    alias = json.loads((ROOT / 'ontology/aliases.json').read_text())['dropped_alias']
    for e in j['scores']:
        ranges = {v: (AMOUNTS.index(x['amount'][0]), AMOUNTS.index(x['amount'][1]), x.get('bound', 'both')) for (v, x) in e['values'].items() if x.get('amount')}
        for name in [e['lesion'], *alias.get(e['lesion'], [])]:
            sh[name, e['attribute']] = ranges
    return (sh, set(j['drop_keys']))

def score_range(sh, lesion, findings):
    """The hull of the ranges the score values on this lesion's findings give (lower-only scores have hi = All), or None."""
    rs = []
    for f in findings:
        if f['presence'] not in ('present', 'absent'):
            continue
        for v in f['values']:
            e = None if v.get('assumed') else sh.get((lesion, v['attribute']), {}).get(v['value'])
            if e and (e[1] == 0) == (f['presence'] == 'absent'):
                rs.append((e[0], FULL[1] if e[2] == 'lower' else e[1]))
    return (min((r[0] for r in rs)), max((r[1] for r in rs))) if rs else None

def label_report(oi, groups, findings, shares=None, drop=frozenset()):
    """-> (N, labels {key: label}, partitions, extras). findings: targets.jsonl's, each with lesion, presence, values, group, from.
    shares, drop: shares_index(score_shares.json)."""
    T = Tree(groups)
    N = T.size(T.top) if T.top else None
    (labels, off_scale, conflicts, applied) = ({}, 0, collections.Counter(), collections.Counter())
    shares = shares or {}
    by = collections.defaultdict(lambda : {'present': [], 'absent': [], 'other': []})
    for f in findings:
        by[f['lesion']]['present' if f['presence'] == 'present' else 'absent' if f['presence'] == 'absent' else 'other'].append(f)

    def put(key, presence, rng=None, assumed=False):
        (lo, hi) = rng or {'absent': (0, 0), 'unknown': FULL}[presence]
        labels[key] = {'presence': presence, 'amount': [AMOUNTS[lo], AMOUNTS[hi]]}
        if assumed:
            labels[key]['assumed_independent'] = True
    for les in oi['lesions']:
        (P, A) = (by[les]['present'], by[les]['absent'])
        if P:
            (lo, hi, ai) = T.amount([f['group'] for f in P], N)
            (presence, rng) = ('present', (lo, hi))
        elif A and T.covers([f['group'] for f in A], N):
            (presence, rng, ai) = ('absent', (0, 0), False)
        else:
            (presence, rng, ai) = ('unknown', FULL, False)
        sr = score_range(shares, les, P + A)
        if sr:
            new = (max(rng[0], sr[0]), min(rng[1], sr[1]))
            if new[0] > new[1]:
                conflicts[les] += 1
            elif new != rng:
                applied[les] += 1
                rng = new
                presence = 'absent' if rng == (0, 0) else 'present' if rng[0] > 0 else presence
        put(les, presence, rng, ai)
        state = presence
        for (attr, vals) in oi['values'][les]:
            stated = [{v['value'] for v in f['values'] if v['attribute'] == attr and (not v.get('assumed'))} for f in P]
            for val in vals:
                key = SEP.join((les, attr, val))
                if key in drop:
                    continue
                if state != 'present':
                    put(key, state)
                else:
                    ids = [f['group'] for (f, s) in zip(P, stated) if val in s]
                    if ids:
                        (lo, hi, ai) = T.amount(ids, N)
                        put(key, 'present', (lo, hi), ai)
                    elif any((not s for s in stated)):
                        put(key, 'unknown')
                    else:
                        put(key, 'absent')
    for f in findings:
        for v in f['values']:
            if not any((a == v['attribute'] and v['value'] in vals for (a, vals) in oi['values'].get(f['lesion'], []))):
                off_scale += 1
    direct = collections.defaultdict(set)
    for f in findings:
        if f['presence'] != 'present' or f['from'] in CODE or f['group'] not in T.g:
            continue
        g = T.eff(f['group'])
        direct[g].add(f['lesion'])
        for v in f['values']:
            if not v.get('assumed') and any((a == v['attribute'] and v['value'] in vals for (a, vals) in oi['values'].get(f['lesion'], []))):
                key = SEP.join((f['lesion'], v['attribute'], v['value']))
                if key not in drop:
                    direct[g].add(key)
    kids = collections.defaultdict(list)
    for (i, x) in T.g.items():
        if x['counted_in'] in T.g and T.eff(i) == i:
            kids[x['counted_in']].append(i)
    parts = []

    def walk(g, seen):
        keys = set(direct[g])
        for a in T.anc(g):
            keys |= direct[a]
        ks = [k for k in kids[g] if k not in seen]
        (n, sz) = (T.size(g), [T.size(k) for k in ks])
        count = (None if n is None or any((x is None for x in sz)) else max(0, n - sum(sz))) if ks else n
        if keys and (count is None or count > 0):
            parts.append({'count': count, 'group': g, 'remainder': bool(ks), 'of': n if ks else None, 'keys': sorted(keys)})
        for k in ks:
            walk(k, seen | {g})
    if T.top:
        walk(T.top, set())
    used_words = collections.Counter()
    for g in {T.eff(f['group']) for f in findings if f['presence'] == 'present' and f['group'] in T.g}:
        w = T.g[g]['size']
        if isinstance(w, str) and (not T.word(g)) and (T.count(g)[0] is None) and (norm_word(w) != 'all'):
            used_words[norm_word(w)] += 1
    return (N, labels, parts, {'unmapped_words': used_words, 'off_scale_values': off_scale, 'score_conflicts': conflicts, 'score_applied': applied})

def selftest():
    ok = lambda c, m: print(('pass ' if c else 'FAIL ') + m) or (c or sys.exit(1))
    onto = {'root': 'R', 'lesions': [{'name': n, 'attributes': [{'name': 'severity', 'values': [{'value': 'mild'}, {'value': 'moderate'}]}] if n == 'x' else [{'name': 'score', 'values': [{'value': v} for v in ('s0', 's1', 's2', 'm1', 'm2')]}] if n == 'y' else []} for n in 'xyzwk']}
    oi = onto_index(onto)
    (sh, drop) = shares_index({'scores': [{'lesion': 'y', 'attribute': 'score', 'values': {'s0': {'amount': ['None', 'None']}, 's1': {'amount': ['Few', 'Few']}, 's2': {'amount': ['Some', 'Many']}, 'm1': {'amount': ['Few', 'Few'], 'bound': 'lower'}, 'm2': {'amount': ['Some', 'Some'], 'bound': 'lower'}, 'none': {}}}], 'drop_keys': ['k|none|none']})
    g = lambda i, size=None, ci='all', **kw: {'id': i, 'size': size, 'counted_in': ci, 'inside': [], 'apart_from': [], 'rest': False, 'region': None, **kw}
    f = lambda les, grp, pres='present', vals=(), src='mapper', att='severity': {'lesion': les, 'presence': pres, 'group': grp, 'from': src, 'values': [{'attribute': att, 'value': v, 'assumed': False} for v in vals]}
    run = lambda groups, fs: label_report(oi, groups, fs, sh, drop)
    am = lambda L, k='x': L[k]['amount']
    E = lambda a, b=None: [a, b or a]
    top = g('all', 12, None)
    (N, L, parts, _) = run([top, g('A', 2), g('B', 1, 'A')], [f('x', 'A'), f('y', 'A'), f('z', 'B')])[:4]
    ok(N == 12 and [am(L, k) for k in 'xyz'] == [E('Few')] * 3 and all((L[k]['presence'] == 'present' for k in 'xyz')), "V's example: 12 glomeruli, 2 with x and y, 1 of them with z: x, y, z [Few, Few]")
    ok(sorted(((p['count'], p['keys']) for p in parts)) == [(1, ['x', 'y']), (1, ['x', 'y', 'z'])], "V's example: partitions {1: x y z} and {1: x y}")
    ok(run([top, g('A', 'some')], [f('x', 'A')])[1]['x'] == {'presence': 'present', 'amount': E('Some')}, 'a word size ("some glomeruli") gives [Some, Some]')
    ok(am(run([top, g('A', 'Occasional')], [f('x', 'A')])[1]) == E('Few') and am(run([top, g('A', 'patchy')], [f('x', 'A')])[1]) == ['Few', 'All'], 'words are matched whole and case-folded; an unmapped word is an unknown extra: [Few, All]')
    ok(run([top, g('A', 'patchy')], [f('x', 'A')])[3]['unmapped_words'] == {'patchy': 1}, 'an unmapped word is logged')
    ok([am(run([top, g('A', w)], [f('x', 'A')])[1]) for w in ('very focal', 'a couple', 'frequent', 'more than half', '>50%', 'majority')] == [E('Few')] * 2 + [E('Some')] + [E('Many')] * 3, 'the added size words')
    ok(am(run([top, g('A', 'at least 6')], [f('x', 'A')])[1]) == ['Many', 'All'] and am(run([top, g('A', 'More than 3')], [f('x', 'A')])[1]) == ['Few', 'All'], 'a lower bound ("at least 6") is [bin(6), bin(N)]')
    ok(am(run([top, g('A', 'up to 5')], [f('x', 'A')])[1]) == ['Few', 'Some'] and am(run([top, g('A', 'at least 2'), g('B', 'up to 2', apart_from=['A'])], [f('x', 'A'), f('x', 'B')])[1]) == ['Few', 'All'], 'an upper bound ("up to 5") is [Few, bin(5)]; a lower bound (2 .. 12) and an upper bound (0 .. 2) add up')
    ok(am(run([top, g('A', 'at least 2'), g('B', 3, apart_from=['A'])], [f('x', 'A'), f('x', 'B')])[1]) == ['Some', 'All'] and run([top, g('A', 'at least 2')], [f('x', 'A')])[3]['unmapped_words'] == {}, 'a lower bound added to exact sizes (5 .. 12) is [Some, All]; a bound is not an unmapped word')
    ok(am(run([top, g('A', 3), g('B', 'at least 2', 'A')], [f('x', 'B')])[1]) == E('Few'), 'a lower bound inside a group of 3 of 12: [bin(2), bin(3)]')
    ok(am(run([top, g('A')], [f('x', 'A')])[1]) == ['Few', 'All'] and am(run([g('all', None, None), g('A', 2)], [f('x', 'A')])[1]) == ['Few', 'All'], 'no count, or N unknown: present [Few, All]')
    ok(am(run([top, g('A', 4), g('B', None, 'A')], [f('x', 'B')])[1]) == ['Few', 'Some'], 'unknown size inside a group of 4 of 12: [Few, Some] (upper size = the group it is counted in)')
    ok(am(run([top, g('A', 1)], [f('x', 'A'), f('x', None, src='inferred from the tree')])[1]) == ['Few', 'All'], 'a present finding with no group adds an unknown extra up to N: 1 of 12 stated plus unknown: [Few, All]')
    ok(am(run([top, g('A', 'some')], [f('x', 'A'), f('x', None)])[1]) == ['Some', 'All'], 'a word plus an unknown extra: [Some, All]')
    ok(am(run([top, g('A', 12)], [f('x', 'A')])[1]) == E('All') and am(run([top, g('A', 6)], [f('x', 'A')])[1]) == E('Many') and (am(run([top, g('A', 3)], [f('x', 'A')])[1]) == E('Few')) and (am(run([top, g('A', 4)], [f('x', 'A')])[1]) == E('Some')) and (am(run([top, g('A', 5)], [f('x', 'A')])[1]) == E('Some')), 'exact cases, lo == hi; bin edges: 12 of 12 All, 6 of 12 Many, 3 of 12 Few, 4 and 5 of 12 Some')
    L = run([top, g('A')], [f('x', 'all', 'absent'), f('y', 'all', 'absent', src='not mentioned')])[1]
    ok(L['x'] == {'presence': 'absent', 'amount': E('None')} and L['y'] == L['x'], 'stated absent, and not mentioned absent, over the whole sample: absent, [None, None]')
    L = run([top, g('A', 3), g('B', 4)], [f('x', 'A'), f('x', 'B')])[1]['x']
    ok(L == {'presence': 'present', 'amount': E('Many'), 'assumed_independent': True}, 'unrelated groups with the same key: sizes summed (7 of 12), flagged')
    ok(am(run([top, g('A', 8), g('B', 8)], [f('x', 'A'), f('x', 'B')])[1]) == E('All'), 'the sum is capped at the total')
    L = run([top, g('A', 3), g('B', 4, apart_from=['A'])], [f('x', 'A'), f('x', 'B')])[1]['x']
    ok(L == {'presence': 'present', 'amount': E('Many')}, 'groups apart from each other: summed, not flagged')
    L = run([top, g('A', 4), g('B', 2, 'A'), g('C', 3, apart_from=['A'])], [f('x', 'A'), f('x', 'B'), f('x', 'C')])[1]['x']
    ok(L == {'presence': 'present', 'amount': E('Many')}, 'a group inside a present group adds nothing; C is apart from A: 4 + 3 of 12, not flagged')
    L = run([top, g('A', 4), g('B', 2, 'A'), g('C', 3, apart_from=['A'])], [f('x', 'B'), f('x', 'C')])[1]['x']
    ok(L == {'presence': 'present', 'amount': E('Some')}, 'apart_from reaches the groups inside: B (inside A) is apart from C: 2 + 3 of 12, not flagged')
    L = run([top, g('A', 4), g('R', None, rest=True, apart_from=['A'])], [f('x', 'R')])[1]['x']
    ok(L['amount'] == E('Many'), 'a rest group takes its size from its parent minus the groups it is apart from (12 - 4 = 8)')
    ok(am(run([top, g('A', 'all', 'B'), g('B', 5)], [f('x', 'A')])[1]) == E('Some'), 'the word "all" is the whole group it is counted in (5 of 12)')
    ok(am(run([top], [f('x', 'all')])[1]) == E('All'), 'present on the top group: [All, All]')
    L = run([top, g('A', 3), g('B', 9, apart_from=['A'], rest=True)], [f('x', 'A'), f('x', 'B', 'absent')])[1]['x']
    ok(L == {'presence': 'present', 'amount': E('Few')}, 'absent in the rest group, present in 3 of 12: the amount is that of the present glomeruli')
    L = run([top, g('A', 3)], [f('x', 'A', 'absent')])[1]['x']
    ok(L == {'presence': 'unknown', 'amount': ['None', 'All']}, 'absent in a subgroup only, nothing present: nothing is said about the rest: unknown [None, All]')
    L = run([top, g('A', 5), g('B', 7, apart_from=['A'])], [f('x', 'A', 'absent'), f('x', 'B', 'absent')])[1]['x']
    ok(L == {'presence': 'absent', 'amount': E('None')}, 'absent in groups that add up to every glomerulus: absent')
    L = run([top, g('A', 2)], [f('x', 'A')])[1]
    ok(L['y'] == {'presence': 'unknown', 'amount': ['None', 'All']} and L['k'] == L['y'], 'a lesion with no finding at all: presence unknown, [None, All]')
    ok(run([top, g('A', 2)], [f('w', 'A', 'not assessable')])[1]['w']['presence'] == 'unknown', 'not assessable: unknown')
    K = lambda a, b=None: 'x' + SEP + 'severity' + SEP + a
    L = run([top, g('A', 2), g('B', 6)], [f('x', 'A', vals=['mild']), f('x', 'B')])[1]
    ok(L[K('mild')] == {'presence': 'present', 'amount': E('Few')} and L[K('moderate')] == {'presence': 'unknown', 'amount': ['None', 'All']}, 'value keys: the stated value counts its groups; a present finding with no value leaves the other values unknown')
    L = run([top, g('A', 2)], [f('x', 'A', vals=['mild'])])[1]
    ok(L[K('moderate')] == {'presence': 'absent', 'amount': E('None')}, 'value keys: every present finding states another value: absent')
    L = run([top, g('A', 2)], [f('x', 'A')])[1]
    ok(L[K('mild')]['presence'] == 'unknown' and L[K('moderate')]['presence'] == 'unknown', 'value keys: lesion present, no value stated: unknown')
    L = run([top], [f('x', 'all', 'absent', vals=['mild'])])[1]
    ok(L['x']['presence'] == 'absent' and L[K('mild')] == {'presence': 'absent', 'amount': E('None')} and (L[K('moderate')]['presence'] == 'absent'), 'value keys: lesion absent: every value key absent')
    L = run([top, g('A', 2), g('B', 'some')], [f('x', 'A', vals=['mild']), f('x', 'B', vals=['mild'])])[1][K('mild')]
    ok(L['amount'] == E('Some') and L['assumed_independent'], 'a number and a word together take the higher bin')
    L = run([top, g('A', 1)], [f('x', 'A', vals=['mild']), f('x', None, vals=['mild'], src='inferred from the tree')])[1][K('mild')]
    ok(L['amount'] == ['Few', 'All'], 'value keys follow the same range logic: stated on 1 glomerulus plus an unknown extra: [Few, All]')
    ok(len(run([top], [])[1]) == 5 + 2 + 5, 'keys: five lesions, two values of one attribute, five of another')
    sc = lambda v, pres='present', grp=None: f('y', grp, pres, [v], 'opus check', att='score')
    r = lambda groups, fs: run(groups, fs)
    L = r([top, g('A', 1)], [f('y', 'A'), sc('s1')])[1]['y']
    ok(L == {'presence': 'present', 'amount': E('Few')}, 'score g1-like, 1 of 12 stated plus the score finding with no group: [Few, All] intersect [Few, Few] = [Few, Few]')
    ok(am(r([top], [sc('s1')])[1], 'y') == E('Few'), 'a score finding alone (no group): [Few, All] intersect [Few, Few]')
    ok(am(r([top], [sc('s2')])[1], 'y') == ['Some', 'Many'], 'score g2-like: [Some, Many]')
    L = r([top, g('A', 'some')], [f('y', 'A'), sc('s2')])[1]['y']
    ok(L['amount'] == ['Some', 'Many'], 'a stated word Some plus the score finding with no group ([Some, All]) intersect the score [Some, Many] = [Some, Many]')
    L = r([top, g('A', 'some')], [f('y', 'A'), sc('s2', 'present', 'A')])[1]['y']
    ok(L['amount'] == E('Some'), 'both on the same group: a stated word [Some, Some] intersect the score [Some, Many] = [Some, Some]')
    L = r([top], [sc('m1')])[1]['y']
    ok(L['amount'] == ['Few', 'All'], 'a lower-bound score with nothing else: [Few, All]')
    L = r([top, g('A', 'some')], [f('y', 'A'), sc('m2', 'present', 'A')])[1]['y']
    ok(L['amount'] == E('Some'), 'lower-bound score m2 ([Some, All]) and a stated word Some: [Some, Some]')
    L = r([top, g('A', 2)], [f('y', 'A'), sc('m2', 'present', 'A')])
    ok(L[1]['y']['amount'] == E('Few') and L[3]['score_conflicts'] == {'y': 1}, 'lower-bound score m2 (lo Some) but 2 of 12 stated: empty intersection, stated kept, logged')
    L = r([top], [sc('m2')])[1]['y']
    ok(L['amount'] == ['Some', 'All'] and L['presence'] == 'present', 'lower-bound score m2 alone: lo raised to Some, hi unchanged')
    L = r([top, g('A', 1, ci='all')], [f('y', 'A'), sc('s2', 'present', 'A')])
    ok(L[1]['y']['amount'] == E('Few') and L[3]['score_conflicts'] == {'y': 1}, 'empty intersection (1 of 12 stated, score [Some, Many]): the stated range is kept and the conflict is logged')
    (L, ex) = r([top, g('A', 3)], [f('y', 'A', 'absent'), sc('s0', 'absent', 'all')])[1:4:2]
    ok(L['y'] == {'presence': 'absent', 'amount': E('None')}, 'score g0-like on an absent finding: absent')
    (L, ex) = r([top, g('A', 3)], [f('y', 'A'), sc('s0', 'absent')])[1:4:2]
    ok(ex['score_conflicts'] == {'y': 1} and L['y']['presence'] == 'present', 'absent score but a present finding: conflict, stated kept')
    L = r([top, g('A', 1)], [f('y', 'A'), sc('m1', 'present', 'A'), sc('s2', 'present', 'A')])
    ok(L[1]['y']['amount'] == E('Few') and (not L[3]['score_conflicts']), 'several score values: the hull of their ranges ([Few, All] and [Some, Many] -> [Few, All]) against 1 of 12 stated: [Few, Few], no conflict')
    L = r([top], [f('y', 'all', vals=['s1'], att='score')])[1]
    ok(L['y|score|s1'] == {'presence': 'present', 'amount': E('All')}, 'the score value keys stay when drop_keys is empty')
    L = label_report(oi, [top, g('A', 2)], [f('x', 'A', vals=['mild'])], sh, {'x|severity|mild'})[1]
    ok('x|severity|mild' not in L and 'x|severity|moderate' in L and (len(L) == 5 + 2 + 5 - 1), 'a key in drop_keys is not output')
    print('selftest ok')
