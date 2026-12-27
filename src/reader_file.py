"""The final labels: the labels of the four models (work/final_v2.zip, made by rebuild.py), changed only by answers of the reader (report, section 5).      python src/reader_file.py <labels out.json>
Known languages: d' = d + 2w (p - t), w 2, t .3, inside the zone |d| < .5; outside it only if the check of judge_wide.py passed (values/judge_wide.json).  Sanskrit: the reader alone, LLM if p > .5.  A text without a valid answer keeps its label.
Prints numbers of texts and answers, never labels."""
import json, os, sys, zipfile; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, judge
HERE, V2, SA = judge.HERE, 'work/final_v2.zip', '98ee271635a2'; KNOWN = '639cc83803c6'; NAMES = ['Arabic', 'Ancient Greek', 'Classical Chinese', 'Latin', 'Sanskrit']
def stored():      # id, language number (order of all programs here; 4 = Sanskrit) and d of every test text for the base decided in values/reader_base.json; labels of final_v2
    b = json.load(open(HERE + '/values/reader_base.json')); assert b['version'] == KNOWN and (b['w'], b['t']) == (2, .3); q, c = (dict(np.load(HERE + '/work/%s_scores.npz' % n)) for n in ('interim_q', 'labels')); assert (q['id'] == c['id']).all() and (q['lang'] == c['lang']).all() and (q['cut'] == c['cut']).all()
    l = q['lang']; board = np.where(np.isin(l, (2, 3, 4)), q['score'] - q['cut'], c['score'] - c['cut']); L = {str(x['id']): x['label'] for x in json.loads(zipfile.ZipFile(HERE + '/' + V2).read('prediction.json'))}; ids = [str(i) for i in q['id']]; assert list(L) == ids and all(L[i] == int(v > 0) for i, v in zip(ids, board)), 'the stored scores do not give the labels of final_v2'
    assert all(i.rsplit('-', 1)[0] == NAMES[k] for i, k in zip(ids, l)), 'language of an id'
    return ids, l, board if b['base'] == 'language' else np.where(l == 4, board, c['score'] - c['cut']), L
def answers(name, version):      # first valid answer of every text, only from the frozen instruction
    judge_version = judge.version; judge.version = lambda: version
    try: return {k: v['p_llm'] / 100 for k, v in judge.known(name)[0].items()}
    finally: judge.version = judge_version
def labels(known, unseen, everywhere):      # p by id for the known languages and for Sanskrit
    ids, l, d, L = stored(); L = dict(L); n = dict(zone=0, zone_answered=0, rest=0, rest_answered=0, sanskrit=0, sanskrit_answered=0); par = dict(w=2, t=.3, on=[0, 1, 2, 3]); p = np.array([known.get(i, np.nan) for i in ids], float); check = judge.moved(d, np.where(l < 4, p, np.nan), l, par)
    for k, i in enumerate(ids):
        what = 'sanskrit' if l[k] == 4 else 'zone' if abs(d[k]) < judge.ZONE else 'rest'; n[what] += 1
        if what == 'sanskrit':
            if i in unseen: L[i] = int(unseen[i] > .5); n[what + '_answered'] += 1
        elif i in known:
            n[what + '_answered'] += 1
            if what == 'zone': L[i] = int(d[k] + 2 * 2 * (known[i] - .3) > 0); assert L[i] == int(check[k] > 0), 'differs from the frozen formula'
            elif everywhere: L[i] = int(d[k] + 2 * 2 * (known[i] - .3) > 0)
    return L, n
if __name__ == '__main__':
    P = HERE + '/values/judge_wide.json'; J = json.load(open(P)) if os.path.exists(P) else dict(used=False); assert not J['used'] or (J['w'], J['t'], J['version']) == (2, .3, KNOWN)
    L, n = labels(answers('test', KNOWN), answers('unseen', SA), J['used']); json.dump(L, open(sys.argv[1], 'w')); print('labels for', len(L), 'texts |', n, '| texts outside the zone', 'read by the reader too' if J['used'] else 'keep the label of final_v2')
