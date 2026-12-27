"""The reader: one text per call, no tools (report, section 5). Instruction, call, reading of the answer, and the rule for texts near the cut.
  python src/judge.py rule values/pick_c2.json        the rule from the stored answers, without any call; writes work/judge_rule.json
The other forms make calls with your own account and need READER=new in the environment; their answers go to work/reader/<set>.jsonl:
  python src/judge.py invented                        one call with an invented passage (setup test)
  python src/judge.py check values/pick_c2.json       asks about the zone texts of C1 and C2 (held-out training texts), then applies the rule
  python src/judge.py cost                            five texts of the seen fold, for tokens and time; never used by a rule
A text that has an answer in the log of its set is not asked again."""
import hashlib, json, os, re, subprocess, sys, tempfile, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import *
from common import load, script, language, HERE, LANGS
from reader_log import calls, NEW
os.umask(0o077); MODEL, EFFORT, ZONE, WS, TS, SHIFT, MOST = 'claude-opus-5-6', 'high', .5, (0, .25, .5, 1, 2), (.3, .4, .5, .6, .7), .2, 270; D = HERE + '/work/reader'; NAME = dict(ar='Old or Classical Arabic', el='Ancient Greek', zh='Classical Chinese', la='Latin')
SYSTEM = """You are a philologist who knows Latin, Ancient Greek, Classical Arabic and Classical Chinese and their literatures. You are given one passage. It is either authentic, that is, written by a human author of the past and taken from an edition, or it was written by a modern large language model in imitation of such a passage.

Judge only from the passage and your own knowledge. No tools, no search.

Authentic passages come from any period and genre in which the language was written, also late, technical, legal, religious or popular texts. They may begin or stop in the middle of a sentence, lack punctuation or vowel signs, and carry traces of an edition. An imitation is often written on the subject of a real passage and may contain real names and quotations.

Work through these points before you decide:
1. Recognition. Do you recognise the wording of the passage itself, not only its subject or a phrase in it? Can you say from which work it comes and how it goes on there?
2. Content. Concrete, odd or unpredictable detail, against generic and evenly balanced phrasing that explains, sums up or draws a moral.
3. Language. Idiom, syntax, particles, word forms and vocabulary true to one period and genre, against modern calques, wrong forms or a mix of periods.
4. Slips. Slips of transmission against slips of a language model.

Layout and punctuation prove nothing. About half of the passages are authentic, and many of them are little known: not recognising a passage is no evidence against it.

Write your analysis in at most 150 words. Then end with exactly these two lines:
SOURCE: author and work if you recognise the passage itself, otherwise none
P: a whole number from 0 to 100, how probable it is that a language model wrote the passage"""
ASK = 'Language: %s\n\n<passage>\n%s\n</passage>'
PACE = 31.      # seconds between two starts: at most 116 calls an hour
version = lambda: hashlib.sha256((SYSTEM + ASK + MODEL + EFFORT).encode()).hexdigest()[:12]
EMPTY = []      # an empty working folder without a name in its path, made before the first call
OFF = 'DISABLE_CLAUDE_MDS DISABLE_AUTO_MEMORY DISABLE_ATTACHMENTS DISABLE_GIT_INSTRUCTIONS DISABLE_ADVISOR_TOOL DISABLE_REFUSAL_FALLBACK DISABLE_MODEL_ACCESS_FALLBACK DISABLE_NONESSENTIAL_TRAFFIC DISABLE_ENVIRONMENT_INFO DISABLE_CURRENT_DATE ENABLE_TELEMETRY'.split()      # no memory files, no other model after a refusal or an error; telemetry only writes the raw bodies to our own folder
def call(prompt, raw):
    """One request in a new, empty session. raw: folder that gets the complete request (documented switch OTEL_LOG_RAW_API_BODIES)."""
    if not EMPTY: EMPTY.append(tempfile.mkdtemp(prefix='judge_', dir='/tmp'))
    os.makedirs(raw, exist_ok=True); env = {k: os.environ[k] for k in ('PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'TMPDIR') if k in os.environ}; env.update({'CLAUDE_CODE_' + k: '1' for k in OFF}, OTEL_LOG_RAW_API_BODIES='file:' + raw, OTEL_LOGS_EXPORTER='none', OTEL_METRICS_EXPORTER='none', OTEL_METRICS_INCLUDE_ACCOUNT_UUID='false', DISABLE_AUTOUPDATER='1')
    c = ['claude', '-p', '--model', MODEL, '--effort', EFFORT, '--system-prompt', SYSTEM, '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands', '--no-session-persistence', '--output-format', 'stream-json', '--verbose']; ev = []
    try: p = subprocess.run(c, input=prompt, capture_output=True, text=True, cwd=EMPTY[0], env=env, timeout=300); err = p.stderr[-300:]
    except subprocess.TimeoutExpired: return [], {}, 'timeout after 300 s'
    for l in p.stdout.split('\n'):
        try: e = json.loads(l); ev += [e] if isinstance(e, dict) and 'type' in e else []
        except ValueError: pass
    return ev, next((e for e in ev[::-1] if e.get('type') == 'result'), {}), err
def answer(ev, r):       # the two lines; anything else is no answer
    t = str(r.get('result') or '').strip(); t = '\n'.join([x for x in t.split('\n') if x.strip()][-3:]); m = re.findall(r'^\W*P\W*:\W*(\d{1,3})\W*$', t, re.M); q = re.search(r'^\W*SOURCE\W*:\s*(.*)$', t, re.M); used = {e['message'].get('model') for e in ev if e.get('type') == 'assistant' and isinstance(e.get('message'), dict)} - {None, '<synthetic>'}
    return dict(p_llm=int(m[0]), source=q.group(1).strip() if q else '') if len(m) == 1 and int(m[0]) <= 100 and not r.get('is_error') and used <= {MODEL} else None
def state(ev, r, err):      # what kind of failure
    t = json.dumps([e for e in ev if e.get('type') != 'assistant'])[-4000:] + str(r.get('result')) + err; lim = [e.get('rate_limit_info', {}).get('status') for e in ev if e.get('type') == 'rate_limit_event']
    if any(x and x != 'allowed' for x in lim) or r.get('is_error') and re.search(r'(usage|session|weekly|hit your|5-hour).{0,30}limit|limit.{0,40}reset', t, re.I): return 'limit'
    return 'refused' if r.get('stop_reason') == 'refusal' or any((e.get('message') or {}).get('stop_reason') == 'refusal' for e in ev if e.get('type') == 'assistant') else 'failed'
LAST = [0.]
def turn():      # waits for the next start
    time.sleep(max(0, LAST[0] + PACE - time.time())); LAST[0] = time.time()
def known(name, new=NEW):       # answers of this instruction, and texts that are closed without one
    have, closed = {}, set()
    for r in calls(name, new):
        if r['version'] == version(): have.setdefault(r['id'], r['answer']) if r['answer'] else r['state'] in ('refused', 'given up') and closed.add(r['id'])
    return have, closed
def ask_all(name, items):      # items: (id, text). One call at a time, at most three tries; a refusal closes a text
    if not NEW: raise SystemExit('This would call the model with your own account. Set READER=new in the environment if you want that.')
    os.makedirs(D, mode=0o700, exist_ok=True); have, closed = known(name, True); todo = [x for x in items if x[0] not in have and x[0] not in closed]; f = open('%s/%s.jsonl' % (D, name), 'a'); t0 = time.time(); print(name, 'texts', len(items), 'already answered', sum(i in have for i, _ in items), 'about %.1f hours' % (len(todo) * PACE / 3600), flush=True)
    for n, (i, text) in enumerate(todo):
        if time.time() + 300 > float(os.environ.get('JUDGE_UNTIL', 'inf')): print('STOPPED BY THE CLOCK after', n, 'texts of', len(todo), '- the others keep the label of the system', flush=True); break
        for k in range(3):
            turn(); q = ASK % (NAME[script(text)], text); raw = '%s/raw/%s/%s_%d_%d' % (D, name, re.sub(r'\W+', '-', i), int(LAST[0]), k); ev, r, err = call(q, raw); a = answer(ev, r); st = 'answered' if a else state(ev, r, err); st = 'given up' if st == 'failed' and k == 2 else st
            f.write(json.dumps(dict(id=i, time=time.strftime('%F %T', time.localtime(LAST[0])), seconds=round(time.time() - LAST[0], 1), version=version(), model=MODEL, effort=EFFORT, attempt=k + 1, state=st, answer=a, reply=r.get('result'), messages=[e.get('message') for e in ev if e.get('type') == 'assistant'], usage=r.get('usage'), error=err, raw=os.path.relpath(raw, D)), ensure_ascii=False) + '\n'); f.flush()
            if any(e.get('rate_limit_info', {}).get('status') not in (None, 'allowed') for e in ev if e.get('type') == 'rate_limit_event') or st == 'limit': print('USAGE LIMIT near or reached: stopped after', n, 'texts of', len(todo), '- go on later with the same command', flush=True); sys.exit(3)
            if a: have[i] = a
            if st != 'failed': break
            time.sleep((60, 300)[k])
        if n % 25 == 24: print('  ', n + 1, 'of', len(todo), round((time.time() - t0) / 60, 1), 'minutes', flush=True)
    print(name, 'answered', sum(i in have for i, _ in items), 'without answer', sum(i not in have for i, _ in items)); return have
def runs(pick):      # d of both runs on the unseen topics, each with the cut of the other run; wt: what a text stands for
    o = lambda p: dict(np.load(HERE + '/scores/' + p + '/scores.npz')); P = json.load(open(pick)); w = P['system']; assert w in 'ABC', 'only for pairs'; out = {}
    M1 = [(o('c1_q'), 'both'), (o('c1_m'), 'norm')]; M2 = [(o('c2_' + k + r), 'both' if k == 'q' else 'norm') for r in dict(A='0', B='1', C='01')[w] for k in 'qm']
    c = {n: [cut([unseen(M[0][0], mean(M, 'raw'), l)], P['shift']) for l in range(4)] for n, M in (('c1', M1), ('c2', M2))}
    for n, M, k in (('c1', M1, 'c2'), ('c2', M2, 'c1')):
        z = M[0][0]; i = z['topic_held']; out[n] = dict(d=(mean(M, 'raw') - np.array(c[k])[z['lang']])[i], y=z['y'][i], lang=z['lang'][i], key=[(int(g), int(e)) for g, e in zip(z['group'][i], z['gen'][i])]); out[n]['wt'] = np.ones(len(out[n]['d']))
    tot = sum(int((np.abs(z['d']) < ZONE).sum()) for z in out.values()); g = np.random.default_rng(17)
    for z in out.values() if tot > MOST else ():
        for l in range(4):
            for c_ in (0, 1): i = np.where((np.abs(z['d']) < ZONE) & (z['lang'] == l) & (z['y'] == c_))[0]; k = max(1, round(len(i) * MOST / tot)) if len(i) else 0; z['wt'][i] = 0; z['wt'][g.permutation(i)[:k]] = len(i) / max(k, 1)
    return out
def errors(z, d, shift=0):      # per language, both classes weigh the same; shift: every d is moved at random by that much
    s = PHI(d / shift) if shift else (d > 0) * 1.; v = np.where(z['y'] == 0, s, 1 - s); return np.array([np.mean([np.average(v[i], weights=z['wt'][i]) for i in ((z['lang'] == l) & (z['y'] == c) for c in (0, 1))]) for l in range(4)])
def moved(d, p, lang, par): i = (np.abs(d) < ZONE) & np.isfinite(p) & np.isin(lang, par['on']); return np.where(i, d + 2 * par['w'] * (np.nan_to_num(p) - par['t']), d)
def fit(Z):      # weight and neutral point with the smallest error under a random shift; languages without a gain stay as they are
    all_ = dict(on=[0, 1, 2, 3]); e = {(w, t): np.mean([errors(z, moved(z['d'], z['p'], z['lang'], dict(all_, w=w, t=t)), SHIFT) for z in Z], 0) for w in WS for t in TS}; w, t = min(e, key=lambda k: (round(e[k].mean(), 6), k[0], abs(k[1] - .5))); return dict(w=w, t=t, on=[l for l in range(4) if e[w, t][l] < e[0, .5][l] - 1e-9])
def zone_items(R):
    T = {(r['group'], r['gen']): r['text'] for r in load()}; return {n: [('%s-%d-%d' % (n, *z['key'][j]), T[z['key'][j]]) for j in np.random.default_rng(1).permutation(np.where((np.abs(z['d']) < ZONE) & (z['wt'] > 0))[0])] for n, z in R.items()}
def rule(R):
    for n, z in R.items(): h = known(n)[0]; z['p'] = np.array([h.get('%s-%d-%d' % (n, *k), {}).get('p_llm', np.nan) for k in z['key']], float) / 100
    r = {}
    for n, k in (('c1', 'c2'), ('c2', 'c1')):
        z = R[n]; i = np.isfinite(z['p']); par = fit([R[k]]); d = moved(z['d'], z['p'], z['lang'], par); r[n] = (errors(z, z['d']).mean(), errors(z, d).mean()); a, b = z['p'][i & (z['y'] == 0)], z['p'][i & (z['y'] == 1)]
        print('%s: answers %d (human %d, LLM %d), AUC of the reader there %.3f, of the system %.3f; right at .5: reader %.2f, system %.2f | from %s: %s | weighted error %.4f -> %.4f, by language %s -> %s' % (n, i.sum(), len(a), len(b), np.mean([(x < b).mean() + .5 * (x == b).mean() for x in a]), np.mean([(x < z['d'][i & (z['y'] == 1)]).mean() for x in z['d'][i & (z['y'] == 0)]]), .5 * (a <= .5).mean() + .5 * (b > .5).mean(), .5 * (z['d'][i & (z['y'] == 0)] <= 0).mean() + .5 * (z['d'][i & (z['y'] == 1)] > 0).mean(), k, par, *r[n], errors(z, z['d']).round(4).tolist(), errors(z, d).round(4).tolist()))
    a, b = (float(np.mean([v[j] for v in r.values()])) for j in (0, 1)); par = fit(list(R.values())); ok = b <= .8 * a and all(v[1] <= v[0] for v in r.values()) and par['w'] > 0; print('mean weighted error %.4f -> %.4f (%+.0f%%): %s, final %s' % (a, b, 100 * (b / a - 1), 'PASSED' if ok else 'NOT PASSED', par)); os.makedirs(HERE + '/work', exist_ok=True); json.dump(dict(used=bool(ok), version=version(), before=a, after=b, **par), open(HERE + '/work/judge_rule.json', 'w')); return ok
def main(argv):
    what = argv[1]
    if what == 'invented':
        ask_all('invented', [('invented-' + EFFORT, INVENTED)]); r = json.loads(open(D + '/invented.jsonl').read().strip().split('\n')[-1]); print({k: r[k] for k in ('state', 'seconds', 'effort', 'reply')}, 'usage', {k: v for k, v in (r['usage'] or {}).items() if isinstance(v, int)}); q = [f for f in os.listdir(D + '/' + r['raw']) if f.endswith('.request.json')]; b = json.loads(open('%s/%s/%s' % (D, r['raw'], q[0])).read()); print('request files', len(q), '| messages', [(m['role'], [x['text'][:70] for x in m['content']]) for m in b['messages']], '| tools', len(b.get('tools', [])))
    if what == 'check':
        R = runs(argv[2]); I = zone_items(R)
        for n, z in R.items(): i = np.abs(z['d']) < ZONE; print(n, 'zone', int(i.sum()), 'of', len(i), '| human', int((i & (z['y'] == 0)).sum()), 'LLM', int((i & (z['y'] == 1)).sum()), '| asked', len(I[n]))
        for n in R: ask_all(n, I[n])
        rule(R)
    if what == 'rule': rule(runs(argv[2]))
    if what == 'cost':      # tokens and seconds on texts of the seen fold near the cut, which the rule never uses; answers are not shown
        o = lambda p: dict(np.load(HERE + '/scores/' + p + '/scores.npz')); z = o('c1_q'); d = mean([(z, 'both'), (o('c1_m'), 'norm')], 'raw'); i = np.where(~z['topic_held'] & (np.abs(d) < ZONE))[0]; T = {(r['group'], r['gen']): r['text'] for r in load()}; K = [(int(z['group'][j]), int(z['gen'][j])) for j in np.random.default_rng(1).permutation(i)[:5]]; ask_all('cost', [('cost-%d-%d' % k, T[k]) for k in K]); print([(json.loads(l)['effort'], json.loads(l)['state'], json.loads(l)['seconds'], (json.loads(l)['usage'] or {}).get('output_tokens')) for l in open(D + '/cost.jsonl')])
INVENTED = 'Cum igitur hiems iam appropinquaret et frumentum in horreis deficere coepisset, magistratus oppidi, qui consilium cotidie habebant, legatos ad vicinos miserunt, ut pecunia aut precibus auxilium impetrarent. Sed vicini, memores iniuriarum quas superiore anno acceperant, responderunt se nihil daturos nisi agri trans flumen siti redderentur. Quo responso allato alii bellum, alii pacem suadebant; senex quidam, nomine Marcellinus, qui tres filios in eodem flumine amiserat, surrexit et dixit famem ferri posse, contumeliam non posse, utramque simul ferre stulti esse.'      # written for this test, from no source
if __name__ == '__main__': main(sys.argv)
