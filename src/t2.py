"""Fine-tunes one pretrained model as a human/LLM classifier on the official training set only.
  python src/t2.py --model Qwen/Qwen3-1.7B-Base --mode lora --out work/q17 --hold check --minutes 35
  --hold final: only the passages of values/final_hold.json are left out; they set the scale of a final model (report, section 4).
  --hold check: never trained on: fold 0, one topic cluster per language (HOLD_TOPIC), generator HOLD_GEN; these are then scored.   --hold fold: only one fold of passages is left out, to set the scale of a final model.   --hold none: everything is trained on.
Reads the raw text and norm(text) (common.py), see --view. Training texts are cut at random places and sometimes lose their punctuation, the same for both classes. One label per text; padding is masked, so a text's score does not depend on its batch."""
import argparse, json, math, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from swap import swap, repunct
from noise import damage, piece, battery
a = argparse.ArgumentParser(); a.add_argument('--model', required=True); a.add_argument('--revision'); a.add_argument('--mode', choices=['lora', 'full'], required=True); a.add_argument('--out', required=True); a.add_argument('--hold', choices=['check', 'fold', 'none', 'final'], default='check')
a.add_argument('--hold-fold', type=int, default=0); a.add_argument('--hold-gen', type=int, default=2); a.add_argument('--hold-topic', default='0,2,0,1'); a.add_argument('--view', default='mix', help='norm, raw, or mix: every training text is read raw or normalised, at random'); a.add_argument('--epochs', type=float, default=1); a.add_argument('--human-copies', type=int, default=2); a.add_argument('--lr', type=float, default=1e-4); a.add_argument('--window', type=int, default=768)
a.add_argument('--texts', type=int, default=16); a.add_argument('--micro', type=int, default=4096, help='tokens per micro-batch with padding'); a.add_argument('--minutes', type=float, default=35, help='limit for training'); a.add_argument('--seed', type=int, default=2027); a.add_argument('--rank', type=int, default=16); a.add_argument('--gc', type=int, default=1); a.add_argument('--variety', type=int, default=0, help='1 = the variety recipe (report, section 3); 2 = 1 and damaged and short texts, not used by the entry'); a.add_argument('--e-max', type=int, default=0, help='at most so many held-out texts per language, class and part'); a.add_argument('--langs', default='0,1,2,3', help='languages that are scored'); a.add_argument('--battery', type=int, default=0, help='also score the robustness battery; 1 = 60 texts per class and language, otherwise so many'); a.add_argument('--battery-views', default='', help='readings for the battery, else those of --views'); a.add_argument('--test', default='', help='official test file: one text at a time, only ids and scores are written'); a.add_argument('--quiet-langs', default='', help='writing systems (ar, el, zh, la) whose test texts are only read without punctuation; not used by the entry'); a.add_argument('--test-known', help='test_scores.npz of a run that was cut off: texts that have a score are not scored again'); a.add_argument('--test-limit', type=int, default=0, help='tests only: the first texts of a stand-in file'); a.add_argument('--views', default='raw,norm,swapped', help='readings that are scored on the held-out texts; the others are left empty'); a.add_argument('--test-oom', type=int, default=0, help='tests only'); a.add_argument('--load', default='', help='saved weights.pt: no training, only scoring'); a.add_argument('--known', default='', help='scores.npz of an earlier run of the same weights: a reading that equals one scored there is taken over, not scored again'); a.add_argument('--session', type=float, default=0, help='minutes of training in this session; then the whole state is written to state.pt and a later session goes on with --resume (processors only)'); a.add_argument('--resume', default='', help='state.pt of an earlier session of the same run'); a.add_argument('--save-every', type=float, default=60, help='minutes between two states of a run with --session'); a.add_argument('--smoke', type=int, default=0); a.add_argument('--device', default='cuda'); a = a.parse_args()
os.makedirs(a.out, exist_ok=True); T0 = time.time(); say = lambda **k: print(json.dumps(dict(s=round(time.time() - T0), **k)), flush=True); dev = torch.device(a.device); cu = a.device == 'cuda'; AMP = cu or (os.path.exists('/proc/cpuinfo') and 'amx_bf16' in open('/proc/cpuinfo').read())      # processors without fast half precision work in fp32
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')

class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base; s.A = nn.Parameter(torch.empty(r, base.in_features)); s.B = nn.Parameter(torch.zeros(base.out_features, r)); nn.init.kaiming_uniform_(s.A, a=math.sqrt(5))
    def forward(s, x): return s.base(x) + F.linear(F.linear(x, s.A.to(x.dtype)), s.B.to(x.dtype)) * 2.
class Net(nn.Module):
    def __init__(s, name, mode, rank, revision=None):
        super().__init__(); from transformers import AutoModel
        if cu and mode == 'lora': from transformers.integrations import sdpa_attention as sa; assert callable(sa.use_gqa_in_sdpa); sa.use_gqa_in_sdpa = lambda *q, **k: False    # T4 has no fast kernel for grouped heads; repeated heads give the same function
        s.lm = AutoModel.from_pretrained(name, revision=revision, dtype=torch.float16 if mode == 'lora' and cu else torch.float32, attn_implementation='sdpa'); s.mode = mode; h = s.lm.config.hidden_size
        if mode == 'lora':
            s.lm.requires_grad_(False); s.lm.config.use_cache = False
            for m in list(s.lm.modules()):
                for n, c in list(m.named_children()):
                    if n in TARGETS and isinstance(c, nn.Linear): setattr(m, n, LoRA(c, rank))
        s.norm = nn.LayerNorm(h); s.head = nn.Linear(h, 2); nn.init.normal_(s.head.weight, std=.01); nn.init.zeros_(s.head.bias); s.drop = nn.Dropout(.1)
    def forward(s, x, m):
        o = s.lm(input_ids=x, attention_mask=m).last_hidden_state.float(); m = m.unsqueeze(-1).float()
        o = (o * m).sum(1) / m.sum(1) if s.mode == 'full' else o[torch.arange(len(x), device=x.device), m.squeeze(-1).sum(1).long() - 1]    # mean of all tokens (encoder), last token (decoder)
        return s.head(s.drop(s.norm(o)))
    def trained(s): return {n: p for n, p in s.named_parameters() if p.requires_grad}

PUNCT = re.compile('[,.;:!?\u0387\u00b7\u060c\u061b\u061f\u3002\uff0c\uff1b\uff1a\uff01\uff1f\u3001]')
def augment(t, zh, rng):
    if rng.random() < .3: t = PUNCT.sub('', t)
    if a.variety == 2 and rng.random() < .2: return piece(t, zh, rng, *((20, 150) if zh else (8, 60))) if t.strip() else t
    w = t if zh else t.split(' ')
    if rng.random() < .6 and len(w) > (80 if zh else 30):
        n = int(len(w) * rng.uniform(.25 if a.variety else .4, 1)); i = int(rng.integers(0, len(w) - n + 1)); w = w[i:i + n]
    return w if zh else ' '.join(w)

def encoder(tok, mode, window):
    lo, hi = ([tok.cls_token_id], [tok.sep_token_id]) if mode == 'full' else ([], [tok.eos_token_id]); k = window - len(lo) - len(hi)
    return lambda T: [lo + i[:k] + hi for i in tok(T, add_special_tokens=False)['input_ids']]
def pack(q, pad):
    L = max(map(len, q)); x = np.full((len(q), L), pad, np.int64); m = np.zeros((len(q), L), np.int64)
    for j, w in enumerate(q): x[j, :len(w)] = w; m[j, :len(w)] = 1
    return torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev)
def micro(lens, order, cap):
    out, cur, L = [], [], 0
    for j in order:
        L2 = max(L, lens[j])
        if cur and L2 * (len(cur) + 1) > cap: out.append(cur); cur, L2 = [], lens[j]
        cur.append(j); L = L2
    return out + [cur] if cur else out
@torch.no_grad()
def score(net, ids, pad, cap=16384):
    net.eval(); p = np.zeros(len(ids), np.float32); n = [len(i) for i in ids]
    for b in micro(n, np.argsort(n)[::-1].tolist(), cap):
        with torch.autocast(a.device, dtype=torch.float16 if cu else torch.bfloat16, enabled=AMP): o = net(*pack([ids[j] for j in b], pad))
        o = o.float(); p[b] = (o[:, 1] - o[:, 0]).cpu().numpy()
    net.train(); return p

TEST_SHA = '45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e'
@torch.no_grad()
def test_scores(net, enc, pad):
    """One text at a time: only the readings of the same text go through the model together. Writes ids, writing system and scores; prints a count and nothing about texts or scores."""
    import hashlib; b = open(a.test, 'rb').read(); assert a.test_limit or hashlib.sha256(b).hexdigest() == TEST_SHA, 'not the official test file'; T = json.loads(b); T = T[:a.test_limit] if a.test_limit else T; keys = [k for k, v in T[0].items() if isinstance(v, str) and k.lower() not in ('id', 'language', 'lang', 'split', 'source')]; assert len(keys) == 1
    net.eval(); VA = [v for v in ('raw', 'norm', 'quiet') if v in a.views.split(',')]; o = {v: np.full(len(T), np.nan, np.float32) for v in ('raw', 'norm', 'quiet')}; t1 = time.time()
    ids = [str(x['id']) for x in T]; sc = [language(x) for x in T]; done = np.zeros(len(T), bool)
    def keep(): np.savez_compressed(a.out + '/test_scores.tmp.npz', id=ids, script=sc, **o); os.replace(a.out + '/test_scores.tmp.npz', a.out + '/test_scores.npz')      # saved every 500 texts; finish.py refuses a file with missing scores
    if a.test_known: K = np.load(a.test_known); assert K['id'].tolist() == ids; [o[v].__setitem__(slice(None), K[v]) for v in o]; done = np.any([np.isfinite(o[v]) for v in o], 0); say(event='test continued', known=int(done.sum()), of=len(T))
    for k, x in enumerate(T):
        if done[k]: continue
        if k % 500 == 499: keep()
        t = x[keys[0]]; V = ['quiet'] if script(t) in a.quiet_langs.split(',') else [v for v in ('raw', 'norm') if v in a.views.split(',')] if a.quiet_langs else VA
        with torch.autocast(a.device, dtype=torch.float16 if cu else torch.bfloat16, enabled=AMP): q = net(*pack(enc([VIEWS[v](t) or 'a' for v in V]), pad))
        q = q.float().cpu().numpy()
        for j, v in enumerate(V): o[v][k] = q[j, 1] - q[j, 0]
        if k % 1000 == 999: say(event='test', texts=k + 1, minutes=round((time.time() - t1) / 60, 1))
    keep(); say(event='test done', texts=len(T), minutes=round((time.time() - t1) / 60, 1)); net.train()

def main():
    from transformers import AutoTokenizer
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); R = load(); R = [r for r in R if r['group'] % 12 == 0] if a.smoke else R; tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision); pad = tok.pad_token_id; enc = encoder(tok, a.mode, a.window); S = json.load(open(HERE + '/values/split.json')); ht = [int(x) for x in a.hold_topic.split(',')]; HF = set(json.load(open(HERE + '/values/final_hold.json'))) if a.hold == 'final' else set()
    for r in R: r['t'] = VIEWS['norm'](r['text']); r['held'] = r['group'] in HF or a.hold in ('check', 'fold') and S['fold'][r['group']] == a.hold_fold or a.hold == 'check' and S['topic'][r['group']] == ht[r['lang']]
    H = [r for r in R if r['y'] == 0 and not r['held'] and len(r['t']) > 20]; M = [r for r in R if r['y'] == 1 and not r['held'] and len(r['t']) > 20 and not (a.hold == 'check' and r['gen'] == a.hold_gen)]; plan = []
    for e in range(math.ceil(a.epochs)):    # per epoch: every human text --human-copies times, as many LLM texts, spread over the generators
        by = {}; [by.setdefault(r['group'], []).append(r) for r in M]; L, HH = [], []; n_t = {}
        for h in H: k = (h['lang'], S['topic'][h['group']]); n_t[k] = n_t.get(k, 0) + 1
        w = np.array([n_t[h['lang'], S['topic'][h['group']]] ** -.5 if a.variety else 1. for h in H]); la = np.array([h['lang'] for h in H])
        for li in range(4): w[la == li] *= a.human_copies / w[la == li].mean()        # every language keeps its share
        for h, c in zip(H, np.floor(w + rng.random(len(H))).astype(int)):      # a human passage and LLM texts of the same passage always equally often
            g = by.get(h['group'], []); HH += [h] * c; L += [g[i % len(g)] for i in (lambda o: [o[x % len(o)] for x in range(c)])(rng.permutation(len(g)))] if g else []
        q = HH + L; plan += [q[i] for i in rng.permutation(len(q))]
    plan = plan[:int(len(plan) * a.epochs / math.ceil(a.epochs))]; plan = plan[:a.smoke * a.texts] if a.smoke else plan
    def read(r):      # a training text as the model reads it: raw or normalised at random; with variety 2 a third of the texts is damaged first
        raw = a.view == 'raw' or a.view == 'mix' and rng.random() < .5
        if a.variety == 2 and rng.random() < .35: t = damage(r['text'], r['lang'] == 2, rng); return t if raw else norm(t)
        return r['text'] if raw else r['t']
    ids = enc([augment(read(r), r['lang'] == 2, rng) for r in plan]); y = torch.tensor([r['y'] for r in plan])
    if a.variety:      # in half of the texts a tenth of the tokens is hidden (encoder) or left out (decoder)
        for k, i in enumerate(ids):
            if rng.random() < .5:
                hit = rng.random(len(i)) < .1; hit[0] = hit[-1] = False; ids[k] = [tok.mask_token_id if h else t for t, h in zip(i, hit)] if a.mode == 'full' else [t for t, h in zip(i, hit) if not h]
    n = [len(i) for i in ids]; say(event='plan', args=vars(a), half_precision=AMP, threads=torch.get_num_threads(), human=len(H), llm=len(M), texts=len(plan), human_share=round(1 - y.float().mean().item(), 3), tokens=sum(n), cut=round(np.mean([k >= a.window for k in n]).item(), 3))
    net = Net(a.model, a.mode, a.rank, a.revision).to(dev); par = net.trained(); [setattr(p, 'data', p.data.float()) for p in par.values()]
    if a.gc and cu: net.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); 
    if a.gc and cu and a.mode == 'lora': net.lm.enable_input_require_grads()
    dec = [p for n_, p in par.items() if p.ndim > 1]; nod = [p for n_, p in par.items() if p.ndim < 2]; opt = torch.optim.AdamW([dict(params=dec, weight_decay=.01), dict(params=nod, weight_decay=0.)], lr=a.lr, betas=(.9, .98)); sc = torch.amp.GradScaler('cuda', init_scale=2.**12, enabled=cu)
    if a.load:
        w = torch.load(a.load, map_location='cpu'); q = net.load_state_dict(w, strict=False); assert not q.unexpected_keys and (set(w) == set(par) if a.mode == 'lora' else not q.missing_keys), 'weights do not fit'; say(event='weights loaded', tensors=len(w)); plan = []
    N = len(plan) // a.texts; order = []        # blocks of 16 steps: similar lengths together, then shuffled
    for k in range(0, N * a.texts, a.texts * 16):
        b = sorted(range(k, min(k + a.texts * 16, N * a.texts)), key=lambda j: n[j]); s = [b[i:i + a.texts] for i in range(0, len(b), a.texts)]; order += [s[i] for i in rng.permutation(len(s))]
    first = spent = 0; same = {k: getattr(a, k) for k in ('model', 'revision', 'mode', 'hold', 'hold_fold', 'hold_gen', 'hold_topic', 'view', 'epochs', 'human_copies', 'lr', 'window', 'texts', 'seed', 'variety', 'smoke')}; assert not (a.session or a.resume) or a.device == 'cpu'
    if a.resume:      # plan and order come out the same, because they only depend on the seed and the settings above
        q = torch.load(a.resume, map_location='cpu', weights_only=True); assert q['same'] == same and q['of'] == N and q['tokens'] == sum(n), 'state of another run'; net.load_state_dict(q['net']); opt.load_state_dict(q['opt']); torch.set_rng_state(q['rng']); first, spent = q['step'], q['spent']; del q; say(event='continued', step=first, of=N, minutes_before=round(spent / 60, 1))
    t0 = time.time(); t1 = t0 - spent; saved = t0; stop = t1 + a.minutes * 60; warm = max(1, int(.06 * N)); tot = c = tk = 0; net.train(); skipped = 0
    def save_state(step):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), step=step, of=N, tokens=sum(n), spent=time.time() - t1, same=same), a.out + '/state.tmp'); os.replace(a.out + '/state.tmp', a.out + '/state.pt'); say(event='state saved', step=step, of=N, minutes=round((time.time() - t1) / 60, 1))
    for step, b in enumerate(order):
        if step < first: continue
        if time.time() > stop: say(event='ended by the clock', step=step, of=N); break
        if a.session and time.time() > t0 + a.session * 60: save_state(step); say(event='SESSION ENDED, to be continued with --resume', step=step, of=N); return
        if a.session and time.time() > saved + a.save_every * 60: save_state(step); saved = time.time()
        f = max(step / N, (time.time() - t1) / (a.minutes * 60)); lr = a.lr * min((step + 1) / warm, max(.02, .5 * (1 + math.cos(math.pi * min(1, f))))); [g.__setitem__('lr', lr) for g in opt.param_groups]
        while True:
            try:
                st = sk = 0
                for m in micro(n, b, a.micro):
                    with torch.autocast(a.device, dtype=torch.float16 if cu else torch.bfloat16, enabled=AMP): o = net(*pack([ids[j] for j in m], pad))
                    l = F.cross_entropy(o.float(), y[m].to(dev), reduction='sum') / a.texts; sc.scale(l).backward(); st += l.item() * a.texts; sk += sum(n[j] for j in m)
                    if a.test_oom and step == 2 and a.micro == a.test_oom: a.test_oom = 0; raise torch.OutOfMemoryError('test')
                tot += st; tk += sk; break
            except torch.OutOfMemoryError:      # the whole step again in smaller pieces; the update stays the same
                o = l = None; opt.zero_grad(set_to_none=True); a.micro = int(a.micro * .7); say(event='out of memory, smaller pieces', step=step, micro=a.micro); assert a.micro >= a.window; torch.cuda.empty_cache() if cu else None
        sc.unscale_(opt); g = torch.nn.utils.clip_grad_norm_(par.values(), 1.); s0 = sc.get_scale(); sc.step(opt); sc.update(); skipped += sc.get_scale() < s0; opt.zero_grad(set_to_none=True); c += len(b)
        if step % 50 == 49 or step in (4, N - 1): say(event='train', step=step + 1, of=N, loss=round(tot / c, 4), lr=round(lr, 7), grad=round(float(g), 2), tokens_per_s=round(tk / (time.time() - t0)), skipped=skipped, gib=round(torch.cuda.max_memory_reserved() / 2**30, 1) if cu else 0); tot = c = 0
    say(event='trained', minutes=round((time.time() - t1) / 60, 1)); a.load or torch.save({k: v.detach().half().cpu() for k, v in (par.items() if a.mode == 'lora' else net.state_dict().items())}, a.out + '/weights.pt'); os.path.exists(a.out + '/state.pt') and os.remove(a.out + '/state.pt')
    if a.hold != 'none':
        E = [r for r in R if r['held'] and (r['y'] == 0 or r['gen'] == a.hold_gen or r['group'] % 4 == [g for g in range(5) if g != a.hold_gen].index(r['gen']))]; top = lambda r: a.hold == 'check' and S['topic'][r['group']] == ht[r['lang']]; E = [r for r in R if r['held'] and (r['y'] == 0 or (r['gen'] - r['group']) % 5 < 2)] if a.hold == 'final' else E; E = [r for r in E if r['y'] == 0 or top(r) or a.hold == 'final' or r['group'] // 4 % 2 == 0]; E = E[::max(1, len(E) // 60)] if a.smoke else E; t1 = time.time(); res = {}
        if a.e_max or a.langs != '0,1,2,3':
            n_ = {}; keep = []
            for i in np.random.default_rng(3).permutation(len(E)): r = E[i]; k = (r['lang'], r['y'], top(r), r['y'] and r['gen'] == a.hold_gen); n_[k] = n_.get(k, 0) + 1; keep += [i] if str(r['lang']) in a.langs.split(',') and n_[k] <= (a.e_max or 10**9) // (1 + r['y']) else []
            E = [E[i] for i in sorted(keep)]
        q = np.random.default_rng(5); texts = dict(raw=[r['text'] for r in E], norm=[r['t'] for r in E], swapped=[swap(r['text'], r['y'], r['lang'], q) for r in E]); q = np.random.default_rng(6); pr = [repunct(r['text'], r['y'], r['lang'], q) for r in E]; texts.update(quiet=[VIEWS['quiet'](r['text']) for r in E], punct_raw=pr, punct=[norm(t) for t in pr])      # quiet: no punctuation at all; punct: marks at random places; both not used by the entry
        if a.known:      # check first: a few texts scored again must agree with the earlier run
            K = np.load(a.known); at = {k: i for i, k in enumerate(zip(K['group'].tolist(), K['gen'].tolist()))}; J = [at[r['group'], r['gen']] for r in E]; assert all(K['y'][j] == r['y'] and K['lang'][j] == r['lang'] for j, r in zip(J, E)); memo = {texts[v][i] or 'a': float(K[v][j]) for v in ('raw', 'norm') for i, j in enumerate(J) if np.isfinite(K[v][j])}
            c = np.random.default_rng(9).choice(len(E), min(12, len(E)), replace=False); d = np.abs(score(net, enc([texts['norm'][i] or 'a' for i in c]), pad) - np.array([K['norm'][J[i]] for i in c])); say(event='check against the earlier run', texts=len(c), largest_difference=round(float(d.max()), 4)); assert d.max() < .5, 'other weights or other texts'
        for name, T in texts.items():      # the swapped reading only decides on held-out topics
            use = [i for i, r in enumerate(E) if name in a.views.split(',') and (name not in ('swapped', 'punct', 'punct_raw') or top(r))]; res[name] = np.full(len(E), np.nan, np.float32)
            if use and a.known: new = sorted({T[i] or 'a' for i in use} - set(memo)); memo.update(zip(new, score(net, enc(new), pad).tolist() if new else [])); res[name][use] = [memo[T[i] or 'a'] for i in use]; say(event='view done', view=name, texts=len(use), new=len(new))
            elif use: res[name][use] = score(net, enc([T[i] or 'a' for i in use]), pad); say(event='view done', view=name, texts=len(use))
        np.savez_compressed(a.out + '/scores.npz', group=[r['group'] for r in E], y=[r['y'] for r in E], gen=[r['gen'] for r in E], lang=[r['lang'] for r in E], fold=[0 if a.hold == 'final' else S['fold'][r['group']] for r in E], topic_held=[top(r) for r in E], **res); say(event='scored', texts=len(E), minutes=round((time.time() - t1) / 60, 1))
    if a.battery:
        B = battery(R, S, ht, a.hold_gen, 60 if a.battery == 1 else a.battery); B = B[::40] if a.smoke else B; o = {v: score(net, enc([VIEWS[v](b['text']) or 'a' for b in B]), pad) if v in (a.battery_views or a.views).split(',') else np.full(len(B), np.nan, np.float32) for v in ('raw', 'norm', 'quiet')}
        np.savez_compressed(a.out + '/battery.npz', **{k: [b[k] for b in B] for k in ('y', 'lang', 'kind', 'group', 'gen')}, **o); say(event='battery done', texts=len(B))
    if a.test: test_scores(net, enc, pad)
    say(event='END', minutes=round((time.time() - T0) / 60, 1))
if __name__ == '__main__': main()
