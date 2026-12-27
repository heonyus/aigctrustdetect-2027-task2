"""Check of the reader on 94 held-out training texts that are NOT near the cut (report, section 5).  python src/judge_wide.py rule: from the stored answers, writes work/judge_wide.json.  READER=new python src/judge_wide.py ask: asks anew"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, judge
PICK = judge.HERE + '/values/pick_c2.json'; J = json.load(open(judge.HERE + '/values/judge_rule.json'))
def draw(R):      # (run, index) of the 94 texts
    g = np.random.default_rng(22); far = {n: np.abs(z['d']) >= judge.ZONE for n, z in R.items()}; bad = {n: (z['d'] > 0) != (z['y'] == 1) for n, z in R.items()}; out = [('c1', i) for i in np.where(far['c1'] & bad['c1'])[0]] + [('c2', i) for i in g.permutation(np.where(far['c2'] & bad['c2'])[0])[:48 - int((far['c1'] & bad['c1']).sum())]]
    for c in (0, 1): A = [(n, i) for n, z in R.items() for i in np.where(far[n] & ~bad[n] & (z['y'] == c))[0]]; out += [A[k] for k in g.permutation(len(A))[:23]]
    return out, far, bad
def rule(R, P):      # P: id -> p
    S, far, bad = draw(R); X = []
    for n, i in S:
        z = R[n]; p = P.get('wide-%s-%d-%d' % (n, *z['key'][i]), np.nan); d = z['d'][i] + (2 * J['w'] * (p - J['t']) if np.isfinite(p) else 0); X.append((bool(bad[n][i]), int(z['y'][i]), int(z['lang'][i]) == 2, (d > 0) == (z['y'][i] == 1), np.isfinite(p)))      # without an answer the label stays
    fix = {q: np.mean([x[3] for x in X if x[0] and x[2] == q] or [0]) for q in (True, False)}; spoil = {c: np.mean([not x[3] for x in X if not x[0] and x[1] == c]) for c in (0, 1)}; n_ = {q: sum(x[0] and x[2] == q for x in X) for q in (True, False)}; res = {}
    print('answers', sum(x[4] for x in X), 'of', len(X), '| repaired: Chinese %.2f of %d, others %.2f of %d | spoiled: human %.3f, LLM %.3f of 23 each' % (fix[True], n_[True], fix[False], n_[False], spoil[0], spoil[1]))
    for n, z in R.items():
        h = judge.known(n)[0]; p = np.array([h.get('%s-%d-%d' % (n, *k), {}).get('p_llm', np.nan) for k in z['key']], float) / 100; d = judge.moved(z['d'], p, z['lang'], dict(w=J['w'], t=J['t'], on=[0, 1, 2, 3])); a, b = np.zeros((4, 2)), np.zeros((4, 2))
        for l in range(4):
            for c in (0, 1):
                i = (z['lang'] == l) & (z['y'] == c); near = i & ~far[n]; e = ((d > 0) != (z['y'] == 1)) * z['wt']; N = z['wt'][i].sum(); out = i & far[n]; wrong = (out & bad[n]).sum(); right = out.sum() - wrong; a[l, c] = (e[near].sum() + wrong) / N; b[l, c] = (e[near].sum() + wrong * (1 - fix[l == 2]) + right * spoil[c]) / N
        res[n] = (a.mean(), b.mean()); print('%s error with the reader in the zone %.4f, everywhere %.4f | by language %s -> %s' % (n, *res[n], a.mean(1).round(4).tolist(), b.mean(1).round(4).tolist()))
    A, B = (float(np.mean([v[j] for v in res.values()])) for j in (0, 1)); ok = B <= .8 * A and all(v[1] <= v[0] for v in res.values()); print('mean %.4f -> %.4f (%+.0f%%): %s' % (A, B, 100 * (B / A - 1), 'PASSED' if ok else 'NOT PASSED')); return dict(used=bool(ok), before=A, after=B, w=J['w'], t=J['t'], version=judge.version())
if __name__ == '__main__':
    R = judge.runs(PICK); S = draw(R)[0]; what = sys.argv[1]; ids = ['wide-%s-%d-%d' % (n, *R[n]['key'][i]) for n, i in S]
    if what == 'ask': T = {(r['group'], r['gen']): r['text'] for r in judge.load()}; o = np.random.default_rng(1).permutation(len(S)); judge.ask_all('wide', [(ids[k], T[R[S[k][0]]['key'][S[k][1]]]) for k in o])
    if what in ('ask', 'rule'): r = rule(R, {k: v['p_llm'] / 100 for k, v in judge.known('wide')[0].items()}); os.makedirs(judge.HERE + '/work', exist_ok=True); json.dump(r, open(judge.HERE + '/work/judge_wide.json', 'w'))
