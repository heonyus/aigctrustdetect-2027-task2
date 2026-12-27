"""The check of judge.py once more, from the same answers, with the members per language of the entry: system C for Arabic and Greek, the Qwen models alone for Chinese and Latin (report, section 5). No call, nothing of the test file.
  python src/reader_base.py      -> work/reader_base.json {base: 'language' or 'C'}"""
import json, os, sys, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np, judge, ratio
from judge import HERE, ZONE, errors, known, mean, version
QWEN, W, T = (2, 3), 2, .3      # Classical Chinese, Latin
o = lambda p: dict(np.load(HERE + '/scores/' + p + '/scores.npz')); rd = lambda n: 'both' if n[0] == 'q' else 'norm'
RUN = {'c1': ({n: o('c1_' + n) for n in ('q', 'm')}, 'C2'), 'c2': ({n: o('c2_' + n) for n in ('q0', 'm0', 'q1', 'm1')}, 'C1')}
def run(name, base):      # base 'language' or 'C'; every text of the unseen topics
    M, other = RUN[name]; z = M['q' if name == 'c1' else 'q0']; i = z['topic_held']; l = z['lang']; s = {k: mean([(M[n], rd(n)) for n in mem], 'raw') for k, mem in (('q', [n for n in M if n[0] == 'q']), ('C', list(M)))}
    d = (np.where(np.isin(l, QWEN) & (base == 'language'), s['q'], s['C']) - np.array(ratio.fit([other], (1, 5)))[l])[i]; h = known(name)[0]; key = [(int(g), int(e)) for g, e in zip(z['group'][i], z['gen'][i])]
    return dict(d=d, y=z['y'][i], lang=l[i], p=np.array([h.get('%s-%d-%d' % (name, *k), {}).get('p_llm', np.nan) for k in key], float) / 100)
def check(base, stand_for=True):
    res = {}
    for n in RUN:
        z = run(n, base); near = np.abs(z['d']) < ZONE; has = np.isfinite(z['p']); w = np.ones(len(near)); bare = 0
        for l in range(4):
            for c in (0, 1):
                k = near & (z['lang'] == l) & (z['y'] == c); a = k & has
                if stand_for and a.any(): w[k] = 0; w[a] = k.sum() / a.sum()
                elif k.any(): bare += int(k.sum())
        z['wt'] = w; new = np.where(near & has, z['d'] + 2 * W * (np.nan_to_num(z['p']) - T), z['d']); a, b = errors(z, z['d']), errors(z, new); res[n] = (a.mean(), b.mean())
        print('  %s: zone %d of %d, answered %d%s | error %.4f -> %.4f | by language %s -> %s' % (n, near.sum(), len(near), (near & has).sum(), ', in cells without an answer %d' % bare if stand_for else '', *res[n], a.round(4).tolist(), b.round(4).tolist()))
    A, B = (float(np.mean([v[j] for v in res.values()])) for j in (0, 1)); ok = B <= .8 * A and all(v[1] <= v[0] for v in res.values()); print('  mean %.4f -> %.4f (%+.0f%%) %s' % (A, B, 100 * (B / A - 1), 'PASSED' if ok else 'NOT PASSED')); return ok, A, B
if __name__ == '__main__':
    assert version() == '639cc83803c6'; print('members per language as in the entry (this decides)'); ok, A, B = check('language'); os.makedirs(HERE + '/work', exist_ok=True); json.dump(dict(base='language' if ok else 'C', passed=bool(ok), before=A, after=B, w=W, t=T, version=version()), open(HERE + '/work/reader_base.json', 'w'))
    print('for information, texts without an answer keep their label'); check('language', False); print('for information, system C computed the same way'); check('C')
