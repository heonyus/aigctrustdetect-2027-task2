"""Damage to a text and short pieces, made from the official training texts only; written for a third training recipe (--variety 2) and a robustness battery. The entry uses neither; t2.py imports the functions."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
def delete(t, zh, rng, r): return ''.join(c for c, k in zip(t, rng.random(len(t))) if k >= r or not c.isalpha())      # letters get lost
def spaces(t, zh, rng, r): return ''.join(c + ' ' if k < r and c.isalpha() else c for c, k in zip(t, rng.random(len(t))))      # blanks inside words
def merge(t, zh, rng, r): return ''.join(c for c, k in zip(t, rng.random(len(t))) if not (c == ' ' and k < r * 2))      # words grow together
def letters(t, zh, rng, r):      # half of the hits: neighbours change places, half: another letter of the same text
    c = list(t); a = [i for i, x in enumerate(c) if x.isalpha()]
    if len(a) < 4: return t
    for j in np.flatnonzero(rng.random(len(a) - 1) < r):
        i, k = a[j], a[j + 1]
        if rng.random() < .5 and k == i + 1: c[i], c[k] = c[k], c[i]
        else: c[i] = t[a[int(rng.integers(len(a)))]]
    return ''.join(c)
def words(t, zh, rng, r):      # words (Chinese: two characters) get lost or change places
    w = re.findall(r'(?s)..?', t) if zh else t.split(' '); o = []
    for x in w:
        k = rng.random()
        if k < r / 2: continue
        o.append(x)
        if k > 1 - r / 2 and len(o) > 1: o[-1], o[-2] = o[-2], o[-1]
    return ('' if zh else ' ').join(o)
KINDS = dict(delete=delete, spaces=spaces, merge=merge, letters=letters, words=words)
def damage(t, zh, rng, lo=.02, hi=.12): k = list(KINDS)[int(rng.integers(len(KINDS)))]; return KINDS[k](t, zh, rng, rng.uniform(lo, hi))
def piece(t, zh, rng, lo, hi):      # a random piece; its length is drawn evenly on the logarithmic scale, in words (Chinese: characters)
    w = t if zh else t.split(); n = min(len(w), int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))); i = int(rng.integers(0, len(w) - n + 1)); return w[i:i + n] if zh else ' '.join(w[i:i + n])
SHORT = {True: (20, 60), False: (8, 25)}; MIDDLE = {True: (60, 150), False: (25, 60)}
def battery(R, S, hold_topic, hold_gen, n=60, seed=11):
    """Fixed set from held-out topics: per language n human texts and n LLM texts (half of the held-out generator), each as it is, as two shorter pieces, damaged in four ways (half of the text), and LLM texts with a quarter of human sentences. Rows: text, y, lang, kind, group, gen."""
    rng = np.random.default_rng(seed); out = []; H = {}
    for l in range(4):
        zh = l == 2; r = [x for x in R if x['lang'] == l and S['topic'][x['group']] == hold_topic[l]]; h = [x for x in r if x['y'] == 0]; a = [x for x in r if x['y'] == 1 and x['gen'] == hold_gen]; b = [x for x in r if x['y'] == 1 and x['gen'] not in (-1, hold_gen)]
        pick = lambda v, k: [v[i] for i in rng.permutation(len(v))[:k]]; T = pick(h, n) + pick(a, n // 2) + pick(b, n - n // 2); hum = [x['text'] for x in h]
        for x in T:
            t = x['text']; w = t if zh else t.split(); half = piece(t, zh, rng, max(2, len(w) // 2), max(3, len(w) // 2 + 1)); add = lambda k, s: out.append(dict(text=s, y=x['y'], lang=l, kind=k, group=x['group'], gen=x['gen']))
            add('whole', t); add('short', piece(t, zh, rng, *SHORT[zh])); add('middle', piece(t, zh, rng, *MIDDLE[zh])); add('half', half)
            add('delete', delete(half, zh, rng, .08)); add('spaces', spaces(half, zh, rng, .08)); add('letters', letters(half, zh, rng, .08)); add('words', words(half, zh, rng, .15))
            if x['y']: q = hum[int(rng.integers(len(hum)))]; m = max(3, len(w) // 6); i = int(rng.integers(0, len(half) if zh else len(half.split()))); u = half if zh else half.split(); p = piece(q, zh, rng, m, m + 1); add('mixed', u[:i] + p + u[i:] if zh else ' '.join(u[:i] + p.split() + u[i:]))
    return out
if __name__ == '__main__':
    R = load(); S = json.load(open(HERE + '/values/split.json')); B = battery(R, S, [1, 2, 3, 2], 4); import collections; print(len(B), collections.Counter((b['kind'], b['y']) for b in B))
    for l in range(4): print(LANGS[l], {k: round(float(np.mean([len(b['text']) for b in B if b['lang'] == l and b['kind'] == k]))) for k in ('whole', 'half', 'middle', 'short', 'delete', 'spaces', 'letters', 'words', 'mixed')})
    C = battery(R, S, [1, 2, 3, 2], 4); assert [c['text'] for c in C] == [b['text'] for b in B]; print('the same set every time')
