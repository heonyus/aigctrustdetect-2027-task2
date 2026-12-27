"""The choice for a language without training texts (report, section 6).  python src/lolo_rule.py scores/lolo reader  -> prints every candidate and the check of the reader, writes work/lolo_rule.json"""
import sys, os, json, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore', category=RuntimeWarning)
import numpy as np
from rule import scale, PHI, SIGMA; from ratio import loss; from common import LANGS, HERE; from reader_log import calls
G = np.round(np.arange(-3, 3.001, .02), 2); LS = range(4); ORDER = ('T', 'm', 'q', 'L', 'C', 'T+L'); TS = (.3, .4, .5, .6, .7)
def err(s, k, c, sd=0, w=None):      # k: 0 human, 1 known generators, 2 unseen generator; error of version 2 for one language
    f = (lambda v: (v > c) * 1.) if not sd else (lambda v: PHI((v - c) / sd)); a, x, n = (f(s[k == j]).mean() for j in (0, 1, 2)); return float(np.mean([loss([(a, 1 - .5 * x - .5 * n)], r) for r in (1, 5)]))
def cut(S, K, on):      # one cut for the languages in 'on'
    e = {c: np.mean([err(S[l], K[l], c, SIGMA) for l in on]) for c in G}; return min(e, key=lambda c: (round(e[c], 9), abs(c)))
def honest(S, K): C = [cut(S, K, [o for o in LS if o != l]) for l in LS]; return [err(S[l], K[l], C[l]) for l in LS], C
def two(x, h, m): return (x - (h + m) / 2) / ((m - h) / 2)      # human -1, LLM +1
def auc(h, m): return float(np.mean([(m > v).mean() + .5 * (m == v).mean() for v in h]))
def table(d):
    K, S, key = {}, {n: {} for n in ORDER}, {}; z = dict(np.load(d + '/zero.npz')); Z = {l: z['x'][z['lang'] == l] for l in LS}
    for l in LS:
        o = {n: dict(np.load('%s/%s%d/lolo.npz' % (d, n, l))) for n in 'qm'}; y, g = o['q']['y'], o['q']['gen']; assert int(o['q']['lang']) == l and all((o['q'][k] == o['m'][k]).all() for k in ('group', 'gen')) and (z['group'][z['lang'] == l] == o['q']['group']).all(); K[l] = np.where(y == 0, 0, np.where(g == 4, 2, 1)); key[l] = list(zip(o['q']['group'].tolist(), g.tolist()))
        for n, reads in (('q', 'both'), ('m', 'norm')): a = np.nanmean(scale(dict(np.load('%s/%s%d/scores.npz' % (d, n, l))), reads), 0); x = o[n]['norm'] if n == 'm' else (o[n]['raw'] + o[n]['norm']) / 2; S[n][l] = (x - a[0]) / a[1]
        S['T'][l] = (S['q'][l] + S['m'][l]) / 2
    for l in LS:
        on = [o for o in LS if o != l]; med = lambda f: [np.mean([np.median(f(Z[o])[K[o] == 0 if c == 0 else K[o] > 0]) for o in on]) for c in (0, 1)]; S['C'][l] = two(Z[l][:, 0], *med(lambda x: x[:, 0]))
        X = np.vstack([Z[o] for o in on]); y = np.concatenate([K[o] > 0 for o in on]) * 1.; mu, sd = X.mean(0), X.std(0) + 1e-9; A = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.where(y == 1, .5 / y.sum(), .5 / (1 - y).sum()); b = np.zeros(A.shape[1])
        for _ in range(50): p = 1 / (1 + np.exp(-A @ b)); b -= np.linalg.solve((A * (w * p * (1 - p))[:, None]).T @ A + 1e-3 * np.diag([0] + [1] * 6), A.T @ (w * (p - y)) + 1e-3 * np.r_[0, b[1:]])
        lin = lambda x: np.c_[np.ones(len(x)), (x - mu) / sd] @ b; S['L'][l] = two(lin(Z[l]), *med(lin)); S['T+L'][l] = (S['T'][l] + S['L'][l]) / 2
    return S, K, key, z
def free(S, K):
    E, C = {}, {}
    for n in ORDER:
        E[n], C[n] = honest(S[n], K); print('%-4s honest error %.4f  by language %s | macro-F1 at 1:1 and 1:5 in the mean %.3f | AUC known %s unseen %s | cuts used %s | error with the best cut of the language itself %s' % (n, np.mean(E[n]), np.round(E[n], 3).tolist(), 1 - np.mean(E[n]), *([round(auc(S[n][l][K[l] == 0], S[n][l][K[l] == j]), 3) for l in LS] for j in (1, 2)), [float(c) for c in C[n]], [round(min(err(S[n][l], K[l], c) for c in G), 3) for l in LS]))
    b = min(np.mean(E[n]) for n in ORDER); n = next(n for n in ORDER if np.mean(E[n]) <= b + .01); return n, C[n], cut(S[n], K, LS)
def reader(S, K, key, n, C, path):
    P = {}; [P.setdefault(r['id'], r['answer']['p_llm'] / 100) for r in calls(path) if r['answer']]; D, p, k = {}, {}, {}; N = {}
    for l in LS: q = np.array([P.get('lolo-%d-%d' % x, np.nan) for x in key[l]]); i = np.isfinite(q); D[l], p[l], k[l], N[l] = (S[n][l] - C[l])[i], q[i], K[l][i], int(i.sum())
    full = lambda on, f, grid: min(grid, key=lambda g: (round(np.mean([err(f(l, g), k[l], 0) for l in on]), 9), abs(g[-1] - .5), g[0]))
    alone, both = (lambda l, g: p[l] - g[-1]), (lambda l, g: D[l] + 2 * g[0] * (p[l] - g[1])); A = [(0, t) for t in TS]; B = [(w, t) for w in (.5, 1, 2) for t in TS]; r = {'free choice on the same texts': [err(D[l], k[l], 0) for l in LS]}
    for name, f, grid in (('reader alone', alone, A), ('joined', both, B)): r[name] = [err(f(l, full([o for o in LS if o != l], f, grid)), k[l], 0) for l in LS]
    print('texts with an answer', N, '| AUC of the reader, known', [round(auc(p[l][k[l] == 0], p[l][k[l] == 1]), 3) for l in LS], 'unseen', [round(auc(p[l][k[l] == 0], p[l][k[l] == 2]), 3) for l in LS]); [print('%-30s error %.4f by language %s' % (a, np.mean(v), np.round(v, 3).tolist())) for a, v in r.items()]
    f, a, b = r.values(); ok = np.mean(a) <= .8 * np.mean(f) and sum(x < y for x, y in zip(a, f)) >= 3; join = ok and np.mean(b) < np.mean(a) and np.mean(b) <= .9 * np.mean(a); print('READER', 'PASSED' if ok else 'NOT PASSED', '| form', 'joined' if join else 'alone' if ok else '-', '| final setting alone', full(LS, alone, A), 'joined', full(LS, both, B)); return dict(error=float(np.mean(b if join else a)), used=bool(ok), joined=bool(join), alone=full(LS, alone, A)[1], both=full(LS, both, B))
if __name__ == '__main__':
    d = sys.argv[1]; S, K, key, z = table(d); n, C, c = free(S, K); print('FREE CHOICE', n, 'final cut', c); out = dict(free=n, cut=float(c), nested=[float(x) for x in C]); print('letters per token of the general model', [round(float(np.mean(z['letters'][z['lang'] == l] / z['tokens'][z['lang'] == l])), 2) for l in LS] if 'letters' in z else '')
    if len(sys.argv) > 2: out['reader'] = reader(S, K, key, n, C, 'lolo')
    os.makedirs(HERE + '/work', exist_ok=True); json.dump(out, open(HERE + '/work/lolo_rule.json', 'w'), indent=1)
