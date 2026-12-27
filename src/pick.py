"""The first choice of the system from the scores of C1 and C2 (report, section 4).  python src/pick.py scores scores [out.json]
Folders hold c1_q, c1_m and c2_q0, c2_m0, c2_q1, c2_m1, each with scores.npz."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import *
from common import LANGS
o = lambda p: dict(np.load(p + '/scores.npz')); G1, G2 = int(os.environ.get('G1', 2)), int(os.environ.get('G2', 4))
if __name__ == '__main__':
    d1, d2 = sys.argv[1:3]; N2 = os.environ.get('N2', 'c2_q0 c2_m0 c2_q1 c2_m1').split(); q, m = o(d1 + '/c1_q'), o(d1 + '/c1_m'); q0, m0, q1, m1 = (o(d2 + '/' + n) for n in N2)
    for a in (m, ): assert (a['group'] == q['group']).all() and (a['gen'] == q['gen']).all()
    for a in (m0, q1, m1): assert (a['group'] == q0['group']).all() and (a['gen'] == q0['gen']).all()
    P1 = [(q, 'both'), (m, 'norm')]; A = [(q0, 'both'), (m0, 'norm')]; B = [(q1, 'both'), (m1, 'norm')]; X = dict(A=A, B=B, C=A + B); part = lambda z, mem: [unseen(z, mean(mem, 'raw'), l) for l in range(4)]
    show = lambda t, v: print('%-34s S %.4f' % (t, v[0]), ' | '.join('%s %s %.3f (%s)' % (k[0], k[1], x.mean(), ' '.join('%.3f' % y for y in x)) for k, x in v[1].items()))
    print('languages:', LANGS); c1 = [cut([p]) for p in part(q, P1)]; print('cut of C1:', c1); show('C1 itself (cut fitted there)', S(q, G1, P1, c1)); R = {}
    for n, mem in X.items(): R[n] = S(q0, G2, mem, c1); show('C2, system ' + n, R[n]); print('   plain cell %.4f   soft error %s   own cut %s' % (plain(q0, G2, mem, c1), [round(float(soft(*p).min()), 4) for p in part(q0, mem)], [cut([p]) for p in part(q0, mem)]))
    for n, mem in (('q plain', A[:1]), ('m plain', A[1:]), ('q variety', B[:1]), ('m variety', B[1:])): v = S(q0, G2, mem, [cut([p]) for p in part(q, P1[:1] if n[0] == 'q' else P1[1:])]); print('C2, %-10s alone S %.4f' % (n, v[0])); R[n] = v
    base = plain(q0, G2, A, c1); ok = {n: plain(q0, G2, X[n], c1) >= base - .005 for n in 'BC'}; best = max('AB', key=lambda n: (R[n][0], n == 'A')) if ok['B'] else 'A'
    w = 'C' if ok['C'] and R[best][0] < R['C'][0] + .003 else best; print('\nchoice by the rule:', w)
    for n in ('q plain', 'q variety'):
        if R[n][0] >= R[w][0] + .003: print('  but', n, 'alone is at least .003 higher'); w = n
    W = X.get(w, A[:1] if w == 'q plain' else B[:1]); W1 = P1 if w in X else P1[:1]; H = {}
    for sg in (.4, .2, .3, .5): a = S(q0, G2, W, [cut([p], sg) for p in part(q, W1)])[0]; b = S(q, G1, W1, [cut([p], sg) for p in part(q0, W)])[0]; H[sg] = (a + b) / 2; print('  shift %.1f: cut of C1 on C2 %.4f, cut of C2 on C1 %.4f, mean %.4f' % (sg, a, b, H[sg]))
    sg = max((.2, .3, .5), key=H.get); sg = sg if H[sg] >= H[.4] + .003 else .4; f = [cut([p, r], sg) for p, r in zip(part(q, W1), part(q0, W))]; print('final: system %s, shift %.1f, cuts %s, honest S %.4f' % (w, sg, f, H[sg]))
    if len(sys.argv) > 3: json.dump(dict(system=w, shift=sg, cuts=f, honest_S=H[sg], order=LANGS), open(sys.argv[3], 'w'), indent=1)
