"""The reader on many texts, up to four calls at the same time, one text per call (report, section 5). Makes calls with your own account:
  READER=new python src/reader_many.py <set> [only the first n texts]
     unseen   the Sanskrit test texts, nearest to the cut first
     zone     test texts of the other languages with |d| < .5, nearest first
     rest     the other test texts of these languages: Chinese, Arabic, Latin, Greek, nearest first
     wide     the 94 held-out training texts of judge_wide.py
Run src/rebuild.py first: it makes the scores in work/. Answers go to work/reader/<log>.jsonl; the same command goes on after a stop.
Exit: 0 every text has an answer or is closed | 3 usage limit or its warning | 5 another model answered | 1 anything else.
Instruction, model, effort, reading of the answer and the kinds of failure come from judge.py unchanged. Prints no answer.
Left out for the release: the parts that watched our account and our computer (usage meter, free memory, number of calls allowed, a time to stop)."""
import collections, heapq, itertools, json, os, re, socket, sys, threading, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge
D, HERE = judge.D, judge.HERE; MOST_AT_ONCE, WAITS = 4, (60, 300)
SETS = dict(wide=('wide', '639cc83803c6'), unseen=('unseen', '98ee271635a2'), zone=('test', '639cc83803c6'), rest=('test', '639cc83803c6'))      # log, version of the instruction
def say(*a): print(time.strftime('%d %b %H:%M:%S'), *a, flush=True)
def online():
    try: socket.create_connection(('api.anthropic.com', 443), 5).close(); return True
    except OSError: return False
def ask_many(name, items):
    """items: (id, text). Returns the exit code."""
    log, version = SETS[name]; assert judge.version() == version, 'not the frozen instruction'; os.makedirs(D, exist_ok=True); path = '%s/%s.jsonl' % (D, log); old = judge.calls(log, True); f = open(path, 'a', encoding='utf8')
    have, closed = judge.known(log, True); failed = collections.Counter(r['id'] for r in old if r['state'] == 'failed' and r['version'] == version); assert len({i for i, _ in items}) == len(items), 'a text twice'
    todo = collections.deque((i, t, failed[i]) for i, t in items if i not in have and i not in closed); later, tick, cond = [], itertools.count(), threading.Condition(); st = dict(code=None, why='', busy=0, n=0, t0=time.time(), open=set()); count = collections.Counter()
    say(name, 'texts', len(items), '| answered before', sum(i in have for i, _ in items), '| closed', sum(i in closed for i, _ in items), '| to ask', len(todo))
    def stop(code, why):
        if st['code'] is None: st.update(code=code, why=why); say(name, 'STOPS:', why)
        cond.notify_all()
    def take():
        with cond:
            while True:
                if st['code'] is not None or not todo and not later and not st['busy']: cond.notify_all(); return None
                x = heapq.heappop(later)[2:] if later and later[0][0] <= time.time() else todo.popleft() if todo else None
                if x: assert x[0] not in st['open'] and x[0] not in have, 'a text in two calls'; st['open'].add(x[0]); st['busy'] += 1; return x
                cond.wait(1)
    def worker(w):
        try:
            while (x := take()):
                i, text, k = x
                while st['code'] is None and not online(): time.sleep(15)
                if st['code'] is not None: break
                start = time.time(); raw = '%s/raw/%s/%s_%d_%d' % (D, log, re.sub(r'\W+', '-', i), int(start * 1000), k); ev, r, err = judge.call(judge.ASK % (judge.NAME[judge.script(text)], text), raw)
                a = judge.answer(ev, r); s = 'answered' if a else judge.state(ev, r, err); s = 'given up' if s == 'failed' and k >= 2 else s; info = [e.get('rate_limit_info') or {} for e in ev if e.get('type') == 'rate_limit_event']; used = {e['message'].get('model') for e in ev if e.get('type') == 'assistant' and isinstance(e.get('message'), dict)} - {None, '<synthetic>'}
                with cond:
                    f.write(json.dumps(dict(id=i, time=time.strftime('%F %T', time.localtime(start)), start=round(start, 3), seconds=round(time.time() - start, 1), worker=w, version=version, model=judge.MODEL, effort=judge.EFFORT, attempt=k + 1, state=s, answer=a, reply=r.get('result'), messages=[e.get('message') for e in ev if e.get('type') == 'assistant'], usage=r.get('usage'), error=err, raw=os.path.relpath(raw, D)), ensure_ascii=False) + '\n'); f.flush()
                    st['busy'] -= 1; st['open'].discard(i); st['n'] += 1; count[s] += 1
                    if a: have[i] = a
                    if s == 'failed': heapq.heappush(later, (time.time() + WAITS[k], next(tick), i, text, k + 1))
                    if s == 'limit' or any(v.get('status') not in (None, 'allowed') or v.get('isUsingOverage') for v in info): stop(3, 'usage limit near or reached')
                    if used - {judge.MODEL}: stop(5, 'another model answered: %s' % sorted(used))
                    if st['n'] % 100 == 0: say(name, 'calls', st['n'], dict(count), '| %.1f a minute' % (st['n'] / (time.time() - st['t0']) * 60), '| left', len(todo) + len(later) + st['busy'])
                    cond.notify_all()
        except BaseException as e:      # a full disk or a mistake here must stop all workers, not one
            with cond: stop(1, 'error in worker %d: %r' % (w, e))
    T = [threading.Thread(target=worker, args=(w,)) for w in range(MOST_AT_ONCE)]; [t.start() for t in T]; [t.join() for t in T]; f.close()
    closed = judge.known(log, True)[1]; say(name, 'ended:', st['why'] or 'all asked', '|', dict(count), '| with an answer', sum(i in have for i, _ in items), 'of', len(items), '| still open', sum(i not in have and i not in closed for i, _ in items)); return st['code'] or 0
def items(name):
    if name == 'wide':
        import judge_wide as W, numpy as np
        R = judge.runs(W.PICK); S = W.draw(R)[0]; T = {(r['group'], r['gen']): r['text'] for r in judge.load()}; o = np.random.default_rng(1).permutation(len(S)); return [('wide-%s-%d-%d' % (n, *R[n]['key'][i]), T[R[n]['key'][i]]) for n, i in (S[k] for k in o)]
    from common import language; X = json.load(open(HERE + '/data/test/2_test.json', encoding='utf8'))
    if name == 'unseen':
        import judge5; judge.script = lambda t: 'sa'; near = judge5.order(); X = [x for x in X if language(x) == 'sa']; assert set(near) == {str(x['id']) for x in X} and len(X) == 1943; return [(str(x['id']), x['text']) for x in sorted(X, key=lambda x: near[str(x['id'])])]
    import reader_file; ids, l, d, _ = reader_file.stored(); X = {str(x['id']): x for x in X}; O = ['ar', 'el', 'zh', 'la']
    if name == 'rest': assert json.load(open(HERE + '/values/judge_wide.json'))['used'], 'the check of judge_wide.py was not passed'
    k = [j for j in range(len(ids)) if l[j] < 4 and (abs(d[j]) < judge.ZONE) == (name == 'zone')]; k.sort(key=lambda j: (0 if name == 'zone' else [2, 0, 3, 1].index(l[j]), abs(d[j])))
    for j in k: x = X[ids[j]]; assert language(x) == judge.script(x['text']) == O[l[j]]
    return [(ids[j], X[ids[j]]['text']) for j in k]
if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in SETS: sys.exit(__doc__)
    if not judge.NEW: sys.exit('This would call the model with your own account. Set READER=new in the environment if you want that.')
    I = items(sys.argv[1]); sys.exit(ask_many(sys.argv[1], I[:int(sys.argv[2])] if len(sys.argv) > 2 else I))
