"""The reader for a language without training texts (report, section 6): judge.py with one change in the instruction, the list of languages also names Sanskrit. Model, effort, form and failures are the same.
  python src/judge5.py show                           the instruction and its version
  READER=new python src/judge5.py lolo                asks about 160 held-out training texts, per language 20 human, 10 of generators 0 to 3, 10 of generator 4
The Sanskrit test texts are asked by reader_many.py."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, judge; from lolo import sample
OLD = 'You are a philologist who knows Latin, Ancient Greek, Classical Arabic and Classical Chinese and their literatures.'; assert judge.SYSTEM.count(OLD) == 1
judge.SYSTEM = judge.SYSTEM.replace(OLD, 'You are a philologist who knows Latin, Ancient Greek, Sanskrit, Classical Arabic and Classical Chinese and their literatures.'); judge.NAME = dict(judge.NAME, sa='Sanskrit')
def lolo_items():      # drawn from the sample all candidates are measured on
    R = judge.load(); out = []; g = np.random.default_rng(160)
    for l in range(4): E = sample(R, l); out += [E[a + i] for a, n in ((0, 20), (200, 10), (400, 10)) for i in np.sort(g.permutation(200)[:n])]
    return [('lolo-%d-%d' % (r['group'], r['gen']), r['text']) for r in (out[i] for i in g.permutation(len(out)))]
def order():      # distance of every Sanskrit test text from the cut of the two Qwen models (made by rebuild.py); reader_many.py asks about the nearest first
    z = np.load(judge.HERE + '/work/interim_q_scores.npz'); return {str(i): abs(float(s - c)) for i, s, c, l in zip(z['id'], z['score'], z['cut'], z['lang']) if l == 4}
if __name__ == '__main__':
    if sys.argv[1] == 'show': print(judge.SYSTEM); print(judge.version(), judge.MODEL, judge.EFFORT)
    if sys.argv[1] == 'lolo': judge.ask_all('lolo', lolo_items())
