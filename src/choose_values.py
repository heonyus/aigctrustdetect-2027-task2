"""Every chosen value of the entry once more, from the stored scores of held-out training texts and the stored answers of the reader on training texts. No model, no network, nothing of the test file; about a minute.
  python src/choose_values.py        prints the values beside those the entry uses; the full output of every step goes to work/choices/"""
import json, os, subprocess, sys, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE); os.makedirs('work/choices', exist_ok=True); J = lambda p: json.load(open(p)); ok = []
def run(name, *c):
    p = subprocess.run([sys.executable, '-W', 'ignore', *c], capture_output=True, text=True); open('work/choices/%s.txt' % name, 'w', encoding='utf8').write(p.stdout)
    if p.returncode: sys.exit(p.stderr)
    f = 'logs/choices/%s.txt' % name; return p.stdout, os.path.exists(f) and open(f, encoding='utf8').read() == p.stdout
def row(what, got, used):
    same = got == used; ok.append(same); print('%-62s %-34s %-34s %s' % (what, got, used, 'same' if same else 'DIFFERENT'))
print('%-62s %-34s %-34s' % ('value', 'chosen here', 'used by the entry'))
from rule import scale
U = J('values/scale.json')
for n, reads in (('f_qa', 'both'), ('f_qb', 'both'), ('t_ma', 'norm'), ('t_mb', 'norm')):
    s = [[round(float(x), 2) for x in v] for v in scale(dict(np.load('scores/final/%s/scores.npz' % n)), reads)]
    for l, x, y in zip(('Arabic', 'Greek', 'Chinese', 'Latin'), s, U[n]): row('scale of %s, %s: middle, half distance' % (n, l), x, y)
t1, a = run('1_system', 'src/pick.py', 'scores', 'scores', 'work/pick_c2.json'); P = J('work/pick_c2.json'); V = J('values/pick_c2.json'); row('system (A plain pair, B variety pair, C all four)', P['system'], V['system']); row('random shift for the cuts', P['shift'], V['shift']); row('cuts, version 1 (used by the first reader rule only)', P['cuts'], V['cuts'])
import ratio
C = J('values/cuts_last.json'); row('cuts of Arabic, Greek, Chinese, Latin (version 2)', ratio.fit(['C1', 'C2'], (1, 5)), C['cuts']); t2, b = run('2_cuts', 'src/ratio.py')
t3, c = run('3_members_per_language', 'src/by_language.py')
for n, used in (('Arabic', 'system C'), ('Ancient Greek', 'system C'), ('Classical Chinese', 'Qwen alone'), ('Latin', 'Qwen alone')): row('members for ' + n, [l for l in t3.split('\n') if l.startswith(n)][0].rsplit('| ', 1)[1], used)
t4, d = run('4_unseen_language', 'src/lolo_rule.py', 'scores/lolo', 'reader'); L = J('work/lolo_rule.json'); W = J('values/lolo_rule.json'); row('Sanskrit without the reader: members, cut', ({'q': 'Qwen alone'}.get(L['free'], L['free']), L['cut']), ('Qwen alone', C['unseen']['cut'])); row('Sanskrit: reader passed, threshold of the reader alone', (L['reader']['used'], L['reader']['alone']), (True, W['reader']['alone']))
t5, e = run('5_reader_near_the_cut', 'src/judge.py', 'rule', 'values/pick_c2.json'); A = J('work/judge_rule.json'); F = J('values/judge_rule.json'); row('reader near the cut: passed, weight w, neutral point t', (A['used'], A['w'], A['t']), (True, F['w'], F['t'])); row('  error before and after', (round(A['before'], 4), round(A['after'], 4)), (round(F['before'], 4), round(F['after'], 4)))
t6, f = run('6_reader_with_final_cuts', 'src/judge2.py', 'values/pick_c2.json'); A = J('work/judge_final.json'); F = J('values/judge_final.json'); row('the same with the final cuts: w, t, languages', (A['w'], A['t'], A['on']), (F['w'], F['t'], F['on']))
t7, g = run('7_reader_far_from_the_cut', 'src/judge_wide.py', 'rule'); A = J('work/judge_wide.json'); F = J('values/judge_wide.json'); row('reader for every text: passed, error before and after', (A['used'], round(A['before'], 4), round(A['after'], 4)), (F['used'], round(F['before'], 4), round(F['after'], 4)))
t8, h = run('8_reader_with_final_members', 'src/reader_base.py'); A = J('work/reader_base.json'); F = J('values/reader_base.json'); row('the same with the members per language of the entry', (A['base'], round(A['before'], 4), round(A['after'], 4)), (F['base'], round(F['before'], 4), round(F['after'], 4)))
print('\n%d of %d values are those of the entry | full output of the steps equal to logs/choices: %s' % (sum(ok), len(ok), [a, b, c, d, e, f, g, h])); sys.exit(not all(ok))
