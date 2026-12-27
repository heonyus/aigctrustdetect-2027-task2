"""The last step of the choice of the reader's weight and threshold (report, section 5): w, t and the languages once more, with the error of the final cut (mean of 1 - macro-F1 at 1 and 5 LLM texts per human text) and the cuts of version 2.
Only if the rule of judge.py has passed (values/judge_rule.json).  python src/judge2.py values/pick_c2.json  -> work/judge_final.json"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, judge, ratio
from judge import HERE, PHI, known, version
def errors2(z, d, shift=0):      # same as judge.errors, but the two error shares of a language go into the official score at both ratios
    s = PHI(d / shift) if shift else (d > 0) * 1.; v = np.where(z['y'] == 0, s, 1 - s); return np.array([np.mean([ratio.loss([[np.average(v[i], weights=z['wt'][i]) for i in ((z['lang'] == l) & (z['y'] == c) for c in (0, 1))]], k) for k in (1, 5)]) for l in range(4)])
def shifted(R, old):      # d against the cut of version 2 from the other run; who was drawn and what a text stands for stay the same
    for n, k in (('c1', 'C2'), ('c2', 'C1')): R[n]['d'] = R[n]['d'] + (np.array(old[k]) - np.array(ratio.fit([k], (1, 5))))[R[n]['lang']]
    return R
def main(pick, answers=None):
    old = {k: [ratio.cut([(np.concatenate([ratio.D[k][l][0]]), np.concatenate(ratio.D[k][l][1:]))]) for l in range(4)] for k in ('C1', 'C2')}; assert old['C1'] == [.12, .04, -.09, -.04], old      # the cuts that judge.runs used
    R = shifted(judge.runs(pick), old); judge.errors = errors2
    for n, z in R.items(): h = answers(n, z) if answers else {k: v['p_llm'] for k, v in known(n)[0].items()}; z['p'] = np.array([h.get('%s-%d-%d' % (n, *k), np.nan) for k in z['key']], float) / 100
    par = judge.fit(list(R.values())); return par, [float(np.mean([errors2(z, d).mean() for z, d in ((z, z['d'] if j == 0 else judge.moved(z['d'], z['p'], z['lang'], par)) for z in R.values())])) for j in (0, 1)], old
if __name__ == '__main__':
    J = json.load(open(HERE + '/values/judge_rule.json')); assert J['used'] and J['version'] == version(), 'the frozen rule was not passed'; par, e, _ = main(sys.argv[1]); json.dump(dict(used=par['w'] > 0, version=version(), before=e[0], after=e[1], **par), open(HERE + '/work/judge_final.json', 'w')); print('final reader', par, 'error %.4f -> %.4f' % tuple(e))
