"""Scale, cut and deciding number of the final system (report, section 4). Functions only.
Scale: per model and language the median of the human texts of the seen fold goes to -1, the median of its LLM texts to +1. Unlike mean and standard deviation of the pooled texts this does not depend on how many texts of each class were scored.
Cut: the place where the fewest texts of unseen topics end up on the wrong side when every score is moved by a random shift of standard deviation SIGMA (both classes weigh the same)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import erf, sqrt
from check import cells, f1
SIGMA = .4; GRID = np.round(np.arange(-1.2, 1.2001, .01), 2); PHI = np.vectorize(lambda x: .5 * (1 + erf(x / sqrt(2)))); WT = dict(raw=.5, norm=.25, swapped=.25)
def reading(z, reads, sit):      # the score a model gives in one situation; norm(swapped text) is taken as norm(text); quiet = without punctuation (not used by the entry), the same in every situation
    if reads == 'quiet': return z['quiet']
    if sit == 'punct': return z['punct'] if reads == 'norm' else (z['punct_raw'] + z['punct']) / 2
    return z['norm'] if reads == 'norm' else (z[sit if sit != 'raw' else 'raw'] + z['norm']) / 2 if sit != 'norm' else z['norm']
def scale(z, reads):
    s = reading(z, reads, 'raw'); seen = ~z['topic_held'] & (z['fold'] == 0); out = []
    for l in range(4):
        h, m = (np.median(s[seen & (z['lang'] == l) & (z['y'] == c)]) for c in (0, 1)); out.append(((h + m) / 2, (m - h) / 2))
    return np.array(out)
def scaled(z, reads, sit, sc=None): sc = scale(z, reads) if sc is None else sc; l = z['lang']; return (reading(z, reads, sit) - sc[l, 0]) / sc[l, 1]
def mean(members, sit): return np.mean([scaled(z, r, sit) for z, r in members], 0)
def soft(h, m, sigma=SIGMA): return np.array([.5 * PHI((h - c) / sigma).mean() + .5 * PHI((c - m) / sigma).mean() for c in GRID])       # share of wrong texts under the random shift, for every cut
def cut(parts, sigma=SIGMA):     # parts: list of (human scores, LLM scores), one per run, equal weight
    v = np.mean([soft(h, m, sigma) for h, m in parts], 0); return float(GRID[int(np.argmin(v))])
def unseen(z, s, l): i = z['topic_held'] & (z['lang'] == l); return s[i & (z['y'] == 0)], s[i & (z['y'] == 1)]
def S(z, gen, members, cuts):    # the number that decided between the systems: cells with unseen topics, situations weighted 2, 1, 1
    C = cells(z, gen); per = {}
    for sit in WT:
        s = mean(members, sit)
        for n in ('new topic', 'both new'):
            a, b = C[n]; v = [f1((s[a & (z['lang'] == l)] > cuts[l]).mean(), (s[b & (z['lang'] == l)] <= cuts[l]).mean()) for l in range(4)]; assert np.isfinite(s[(a | b)]).all(); per[sit, n] = np.array(v)
    return sum(WT[k] * np.mean([per[k, n].mean() for n in ('new topic', 'both new')]) for k in WT), per
def plain(z, gen, members, cuts): a, b = cells(z, gen)['plain']; s = mean(members, 'raw'); return float(np.mean([f1((s[a & (z['lang'] == l)] > cuts[l]).mean(), (s[b & (z['lang'] == l)] <= cuts[l]).mean()) for l in range(4)]))
