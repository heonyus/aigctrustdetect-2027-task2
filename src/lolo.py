"""Leave one language out (report, section 6): t2.py trains on three languages, then this scores a fixed sample of the fourth with the model in memory.
  python src/lolo.py <language 0..3 that is left out> <arguments of t2.py>        writes <out>/scores.npz (seen languages, for the scale) and <out>/lolo.npz"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from common import load, VIEWS
def sample(R, l, gen=4, n=200):      # 200 human texts, 200 of the known generators, 200 of the unseen one; the same for every candidate
    g = np.random.default_rng(2100 + l); R = [r for r in R if r['lang'] == l]; out = []
    for part in ([r for r in R if r['y'] == 0], [r for r in R if r['y'] == 1 and r['gen'] != gen], [r for r in R if r['gen'] == gen]): out += [part[i] for i in np.sort(g.permutation(len(part))[:n])]
    return out
if __name__ == '__main__':
    L = int(sys.argv[1]); sys.argv = ['t2.py'] + sys.argv[2:]; import t2; full = load(); t2.load = lambda: [r for r in full if r['lang'] != L]; t2.a.test = 'left-out language'
    def left_out(net, enc, pad):
        E = sample(full, L); E = E[::max(1, len(E) // 24)] if t2.a.smoke else E; o = {v: t2.score(net, enc([VIEWS[v](r['text']) or 'a' for r in E]), pad) for v in t2.a.views.split(',')}
        np.savez_compressed(t2.a.out + '/lolo.npz', lang=L, group=[r['group'] for r in E], gen=[r['gen'] for r in E], y=[r['y'] for r in E], **o); t2.say(event='left-out language scored', lang=L, texts=len(E))
    t2.test_scores = left_out; t2.main(); [os.remove(t2.a.out + '/' + f) for f in ('weights.pt',) if os.path.exists(t2.a.out + '/' + f)]
