"""Asks the reader about one text, exactly as we did: one call of Claude Code with a new empty session, no tools, no memory. Needs Claude Code (we used 2.1.354) signed in with your own account; every call is paid by it.
  python src/ask_one.py --id Latin-12                              a record of data/test/2_test.json
  python src/ask_one.py --file passage.txt --language "Latin"      your own text; Arabic, Ancient Greek, Classical Chinese, Latin or Sanskrit
  python src/ask_one.py --id Latin-12 --show                       prints the command, the environment and the message, makes no call"""
import argparse, json, os, shlex, sys, tempfile; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge; from common import HERE, FIELD, language
a = argparse.ArgumentParser(); a.add_argument('--id'); a.add_argument('--file'); a.add_argument('--language'); a.add_argument('--show', action='store_true'); a = a.parse_args()
if a.id: x = next((x for x in json.load(open(HERE + '/data/test/2_test.json', encoding='utf8')) if str(x['id']) == a.id), None) or sys.exit('no such record')
else: x = dict(id='own text', text=open(a.file, encoding='utf8').read(), language=a.language)
s = language(x)
if s == 'sa': import judge5      # the instruction that also names Sanskrit
q = judge.ASK % (judge.NAME[s], x['text']); raw = tempfile.mkdtemp(prefix='reader_', dir='/tmp')
if a.show:
    run = judge.subprocess.run
    def show(c, **k): print('instruction', judge.version(), '\n\nCOMMAND, in an empty folder\n' + ' '.join(map(shlex.quote, c)), '\n\nENVIRONMENT, besides PATH, HOME, USER, LOGNAME, LANG and TMPDIR\n' + '\n'.join('%s=%s' % (n, v) for n, v in k['env'].items() if n not in ('PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'TMPDIR')), '\n\nSTANDARD INPUT\n' + k['input']); sys.exit()
    judge.subprocess.run = show
ev, r, err = judge.call(q, raw); v = judge.answer(ev, r); print(r.get('result') or err); print('\nstate:', 'answered' if v else judge.state(ev, r, err), '| probability that a language model wrote it:', v and v['p_llm'], '%', '| complete request and response:', raw)
if v and s == 'sa': print('label of the entry for this language would be', int(v['p_llm'] > 50))
elif v: print('label: 1 if d + 4 * (%.2f - 0.3) > 0, d = score of the models minus the cut of the language' % (v['p_llm'] / 100))
