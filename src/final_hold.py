"""Draws the passages that only set the scale of the final models: whole groups of near-duplicates from fold 1, 50 passages per language. Written once."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
R = load(); S = json.load(open(HERE + '/values/split.json')); rng = np.random.default_rng(11); out = []
for li in range(4):
    H = {r['group']: clean(r['text']) for r in R if r['lang'] == li and r['y'] == 0}; n = 12 if li == 2 else 40; par = {k: k for k in H}; first = {}
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for k, t in H.items():
        for i in range(len(t) - n + 1):
            o = first.setdefault(t[i:i + n], k)
            if o != k: par[f(k)] = f(o)
    comp = {}; [comp.setdefault(f(k), []).append(k) for k in H if S['fold'][k] == 1]; full = {f(k) for k in H if S['fold'][k] != 1}; assert not full & set(comp); c = [v for v in comp.values() if len(v) <= 3]; got = []
    for i in rng.permutation(len(c)):
        if len(got) + len(c[i]) <= 50: got += c[i]
    assert len(got) == 50; out += got; print(LANGS[li], 'topics of the 50:', np.bincount([S['topic'][k] for k in got], minlength=5).tolist())
os.makedirs(HERE + '/work', exist_ok=True); json.dump(sorted(out), open(HERE + '/work/final_hold.json', 'w')); print(len(out), 'passages'); print('work/final_hold.json is the same as values/final_hold.json:', sorted(out) == json.load(open(HERE + '/values/final_hold.json')))
