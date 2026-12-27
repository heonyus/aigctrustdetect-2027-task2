"""Compares systems on the texts that a --hold check run never saw.  python src/check.py name=scores.npz[:key] ...   Balanced macro-F1: human and LLM texts weigh the same in every cell."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LANGS
import numpy as np
from sklearn.metrics import roc_auc_score
def f1(fp, fn):   # human called LLM, LLM called human, as rates; both classes weigh one half
    return ((1 - fp) / (2 * (1 - fp) + fn + fp) + (1 - fn) / (2 * (1 - fn) + fp + fn))
def cells(z, gen):
    y, g, t = z['y'], z['gen'], z['topic_held']; seen = ~t & (z['fold'] == 0); out = {}
    for n, h, m in (('plain', seen, g != gen), ('new generator', seen, g == gen), ('new topic', t, g != gen), ('both new', t, g == gen)): out[n] = (h & (y == 0), h & (y == 1) & m)
    return out
def table(name, z, s, gen, cut=0.):
    rows = {}
    for n, (h, m) in cells(z, gen).items():
        v = []
        for li in range(4):
            a, b = s[h & (z['lang'] == li)], s[m & (z['lang'] == li)]; v.append((f1((a > cut).mean(), (b <= cut).mean()), (a > cut).mean(), (b <= cut).mean(), roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])))
        v = np.array(v); rows[n] = v; print('%-14s %-14s mean F1 %.4f | %s | human wrong %s | LLM wrong %s | AUC %.4f' % (name, n, v[:, 0].mean(), ' '.join('%.3f' % x for x in v[:, 0]), ' '.join('%.3f' % x for x in v[:, 1]), ' '.join('%.3f' % x for x in v[:, 2]), v[:, 3].mean()))
    return rows
if __name__ == '__main__':
    gen = int(os.environ.get('GEN', 2)); print('order of languages:', LANGS)
    for p in sys.argv[1:]:
        n, f = p.split('='); f, _, k = f.partition(':'); z = np.load(f); table(n, z, z[k or 'whole'], gen)
