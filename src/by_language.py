"""Made on 25 December, after a first complete file had been built: which members read which language, decided on held-out TRAINING texts only (unseen topics of C1 and C2, raw, fixed cuts of version 2).
Rule: system C (all four models) stays unless the Qwen models alone have the higher macro-F1 in BOTH runs at BOTH class ratios (1:1 and 1:5 LLM texts per human text).
Nothing of the test file is read for the choice.      python src/by_language.py            measure
python src/by_language.py <qwen only.zip> <system C.zip> <labels.json>                    also take the labels of the two built files by language"""
import os, sys, json, zipfile, collections, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np
from rule import mean
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); o = lambda p: dict(np.load(H + '/scores/' + p + '/scores.npz')); rd = lambda n: 'both' if n[0] == 'q' else 'norm'
RUN = {'C1': ({n: o('c1_' + n) for n in ('q', 'm')}, 2), 'C2': ({n: o('c2_' + n) for n in ('q0', 'm0', 'q1', 'm1')}, 4)}
CUT = np.array([-.12, -.06, -.13, -.02]); LANG = ['Arabic', 'Ancient Greek', 'Classical Chinese', 'Latin']
def mf(h, m, r):      # h human texts wrong, m LLM texts missed, r LLM texts per human text
    f = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn); return (f(r * (1 - m), h, r * m) + f(1 - h, r * m, h)) / 2
D = {}
for run, (Z, new) in RUN.items():
    z = Z['q' if run == 'C1' else 'q0']; t, y, l, g = z['topic_held'], z['y'], z['lang'], z['gen'] == new
    P = {k: mean([(Z[n], rd(n)) for n in mem], 'raw') > CUT[l] for k, mem in (('q', [n for n in Z if n[0] == 'q']), ('C', list(Z)))}
    D[run] = (P, [[np.where(t & (l == k) & c)[0] for c in (y == 0, (y == 1) & ~g, (y == 1) & g)] for k in range(4)])
def err(p, c): return p[c[0]].mean(), ((~p[c[1]]).mean() + (~p[c[2]]).mean()) / 2
def table(run): P, cell = D[run]; return {s: np.array([[mf(*err(P[s], cell[k]), r) for r in (1, 5)] for k in range(4)]) for s in P}
T = {run: table(run) for run in D}; better = {run: (T[run]['q'] > T[run]['C']).all(1) for run in D}; Q = better['C1'] & better['C2']
for k, n in enumerate(LANG): print('%-18s' % n, ' | '.join('%s Qwen %.4f %.4f, C %.4f %.4f' % (run, *T[run]['q'][k], *T[run]['C'][k]) for run in T), '|', 'Qwen alone' if Q[k] else 'system C')
def pooled(run, pick, draw=None):      # languages weigh the same
    P, cell = D[run]; E = np.array([err(P[pick[k]], draw[k] if draw else cell[k]) for k in range(4)]).mean(0); return np.array([mf(*E, 1), mf(*E, 5)])
PICK = {'Qwen alone': ['q'] * 4, 'system C': ['C'] * 4, 'by language': ['q' if x else 'C' for x in Q]}; R = np.random.default_rng(0)
for run in D:
    print(run, ' | '.join('%s %.4f %.4f' % (n, *pooled(run, p)) for n, p in PICK.items()))
    for other, own in (('C2', 'C1'), ('C1', 'C2')):
        if own == run: print('   chosen on', other, 'alone, read on', run, ': %.4f %.4f' % tuple(pooled(run, ['q' if x else 'C' for x in better[other]])))
    B = [[[R.choice(c, len(c)) for c in k] for k in D[run][1]] for _ in range(2000)]
    for n in ('Qwen alone', 'system C'): d = np.array([pooled(run, PICK['by language'], b) - pooled(run, PICK[n], b) for b in B]); print('   by language minus', n, ' '.join('%+.4f [%+.4f, %+.4f]' % (m, a, b) for m, a, b in zip(pooled(run, PICK['by language']) - pooled(run, PICK[n]), *np.quantile(d, [.025, .975], 0))))
if len(sys.argv) == 4:
    a, b = (json.loads(zipfile.ZipFile(p).read('prediction.json')) for p in sys.argv[1:3]); assert [x['id'] for x in a] == [x['id'] for x in b] and len(a) == 7031; of = lambda x: str(x['id']).rsplit('-', 1)[0]
    names = set(map(of, a)); assert names == set(LANG) | {'Sanskrit'}, names; use = {n: 'q' if Q[k] else 'C' for k, n in enumerate(LANG)} | {'Sanskrit': 'q'}; assert all(x['label'] == y['label'] for x, y in zip(a, b) if of(x) == 'Sanskrit')
    json.dump({str(x['id']): int((x if use[of(x)] == 'q' else y)['label']) for x, y in zip(a, b)}, open(sys.argv[3], 'w')); print('labels written for', len(a), 'texts;', use)
