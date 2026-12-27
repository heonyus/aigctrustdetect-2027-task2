"""How much does the class ratio of the test file matter for the cut?  Official score = mean of the two class F1 over ALL texts, so the ratio counts.  Training file: 1 human text to 5 LLM texts.
Held-out training texts only, unseen topics, situation raw.  fit(['C1', 'C2'], (1, 5)) gives the cuts of the entry (version 2, report, section 4)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import *; from common import LANGS, HERE
o = lambda p: dict(np.load(p + '/scores.npz')); rd = lambda n: 'both' if n[0] == 'q' else 'norm'
RUN = {'C1': ({n: o(HERE + '/scores/c1_' + n) for n in ('q', 'm')}, 2), 'C2': ({n: o(HERE + '/scores/c2_' + n) for n in ('q0', 'm0', 'q1', 'm1')}, 4)}; D = {}
for r, (Z, hg) in RUN.items():
    z = next(iter(Z.values())); s = np.mean([scaled(v, rd(n), 'raw') for n, v in Z.items()], 0); t = z['topic_held']; D[r] = [(s[t & (z['lang'] == l) & (z['y'] == 0)], s[t & (z['lang'] == l) & (z['y'] == 1) & (z['gen'] != hg)], s[t & (z['lang'] == l) & (z['gen'] == hg) & (z['y'] == 1)]) for l in range(4)]
def ab(r, l, c, sd): h, x, n = D[r][l]; f = (lambda v: (v >= c).mean()) if not sd else (lambda v: PHI((v - c) / sd).mean()); return f(h), 1 - .5 * f(x) - .5 * f(n)      # human texts called LLM; LLM texts missed, half of them from the unseen generator
def loss(P, k):      # 1 - macro-F1 over all texts, k LLM texts per human text; P = [(a, b)] per language, equally many texts in each
    a, b = np.mean(P, 0); tp, fn, fp = 1 - a, a, k * b; tn = k * (1 - b); return 1 - (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
KS = {'1:1': (1,), '1:5': (5,), 'both': (1, 5)}
def fit(runs, ks):      # cut per language with the smallest error under the random shift of rule.py
    out = []
    for l in range(4):
        A = {c: np.mean([ab(r, l, c, SIGMA) for r in runs], 0) for c in GRID if -.7 <= c <= .7}; out.append(min(A, key=lambda c: (np.mean([loss([A[c]], k) for k in ks]), abs(c))))
    return [round(float(c), 2) for c in out]
if __name__ == '__main__':
    now = [.04, .03, .01, .08]; print('cut of the rule (equal classes), C1 and C2 together', now); C = {n: {'C1': fit(['C1'], ks), 'C2': fit(['C2'], ks), 'all': fit(['C1', 'C2'], ks)} for n, ks in KS.items()}
    for n in C: print('cuts fitted for ratio', n, C[n])
    print('\npooled macro-F1 on unseen topics, cut taken from the OTHER run'); print('%-22s' % 'cut fitted for', ' '.join('%-24s' % ('test ratio 1:%d' % k) for k in (1, 2, 5)))
    for n in C: print('%-22s' % n, ' '.join('C2 %.4f  C1 %.4f      ' % tuple(1 - loss([ab(r, l, C[n][q][l], 0) for l in range(4)], k) for r, q in (('C2', 'C1'), ('C1', 'C2'))) for k in (1, 2, 5)))
