"""The version of t2.py that made the runs c2_q0, c2_m0, c2_q1, c2_m1; kept because the cuts rest on them (README, section 6). The current t2.py gives the same training texts.
Fine-tunes one pretrained model as a human/LLM classifier on the official training set only.
  python src/earlier/t2_c2.py --model Qwen/Qwen3-1.7B-Base --mode lora --out work/q17 --hold check --minutes 35
  --hold check: never trained on: fold 0, one topic cluster per language (HOLD_TOPIC), generator HOLD_GEN; these are then scored.   --hold fold: only one fold of passages is left out, to set the scale of a final model.   --hold none: everything is trained on.
Reads the raw text and norm(text) (common.py), see --view. Training texts are cut at random places and sometimes lose their punctuation, the same for both classes. One label per text; padding is masked, so a text's score does not depend on its batch."""
import argparse, json, math, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from swap import swap
a = argparse.ArgumentParser(); a.add_argument('--model', required=True); a.add_argument('--revision'); a.add_argument('--mode', choices=['lora', 'full'], required=True); a.add_argument('--out', required=True); a.add_argument('--hold', choices=['check', 'fold', 'none'], default='check')
a.add_argument('--hold-fold', type=int, default=0); a.add_argument('--hold-gen', type=int, default=2); a.add_argument('--hold-topic', default='0,2,0,1'); a.add_argument('--view', default='mix', help='norm, raw, or mix: every training text is read raw or normalised, at random'); a.add_argument('--epochs', type=float, default=1); a.add_argument('--human-copies', type=int, default=2); a.add_argument('--lr', type=float, default=1e-4); a.add_argument('--window', type=int, default=768)
a.add_argument('--texts', type=int, default=16); a.add_argument('--micro', type=int, default=4096, help='tokens per micro-batch with padding'); a.add_argument('--minutes', type=float, default=35, help='limit for training'); a.add_argument('--seed', type=int, default=2027); a.add_argument('--rank', type=int, default=16); a.add_argument('--gc', type=int, default=1); a.add_argument('--variety', type=int, default=0, help='1 = the variety recipe (report, section 3)'); a.add_argument('--views', default='raw,norm,swapped', help='readings that are scored on the held-out texts; the others are left empty'); a.add_argument('--test-oom', type=int, default=0, help='tests only'); a.add_argument('--smoke', type=int, default=0); a.add_argument('--device', default='cuda'); a = a.parse_args()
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

def main():
    from transformers import AutoTokenizer
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); R = load(); R = [r for r in R if r['group'] % 12 == 0] if a.smoke else R; tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision); pad = tok.pad_token_id; enc = encoder(tok, a.mode, a.window); S = json.load(open(HERE + '/values/split.json')); ht = [int(x) for x in a.hold_topic.split(',')]
    for r in R: r['t'] = VIEWS['norm'](r['text']); r['held'] = a.hold != 'none' and S['fold'][r['group']] == a.hold_fold or a.hold == 'check' and S['topic'][r['group']] == ht[r['lang']]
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
    ids = enc([augment(r['text'] if a.view == 'raw' or a.view == 'mix' and rng.random() < .5 else r['t'], r['lang'] == 2, rng) for r in plan]); y = torch.tensor([r['y'] for r in plan])
    if a.variety:      # in half of the texts a tenth of the tokens is hidden (encoder) or left out (decoder)
        for k, i in enumerate(ids):
            if rng.random() < .5:
                hit = rng.random(len(i)) < .1; hit[0] = hit[-1] = False; ids[k] = [tok.mask_token_id if h else t for t, h in zip(i, hit)] if a.mode == 'full' else [t for t, h in zip(i, hit) if not h]
    n = [len(i) for i in ids]; say(event='plan', args=vars(a), half_precision=AMP, threads=torch.get_num_threads(), human=len(H), llm=len(M), texts=len(plan), human_share=round(1 - y.float().mean().item(), 3), tokens=sum(n), cut=round(np.mean([k >= a.window for k in n]).item(), 3))
    net = Net(a.model, a.mode, a.rank, a.revision).to(dev); par = net.trained(); [setattr(p, 'data', p.data.float()) for p in par.values()]
    if a.gc and cu: net.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); 
    if a.gc and cu and a.mode == 'lora': net.lm.enable_input_require_grads()
    dec = [p for n_, p in par.items() if p.ndim > 1]; nod = [p for n_, p in par.items() if p.ndim < 2]; opt = torch.optim.AdamW([dict(params=dec, weight_decay=.01), dict(params=nod, weight_decay=0.)], lr=a.lr, betas=(.9, .98)); sc = torch.amp.GradScaler('cuda', init_scale=2.**12, enabled=cu)
    N = len(plan) // a.texts; order = []        # blocks of 16 steps: similar lengths together, then shuffled
    for k in range(0, N * a.texts, a.texts * 16):
        b = sorted(range(k, min(k + a.texts * 16, N * a.texts)), key=lambda j: n[j]); s = [b[i:i + a.texts] for i in range(0, len(b), a.texts)]; order += [s[i] for i in rng.permutation(len(s))]
    t1 = time.time(); stop = t1 + a.minutes * 60; warm = max(1, int(.06 * N)); tot = c = tk = 0; net.train(); skipped = 0
    for step, b in enumerate(order):
        if time.time() > stop: say(event='ended by the clock', step=step, of=N); break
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
        if step % 50 == 49 or step in (4, N - 1): say(event='train', step=step + 1, of=N, loss=round(tot / c, 4), lr=round(lr, 7), grad=round(float(g), 2), tokens_per_s=round(tk / (time.time() - t1)), skipped=skipped, gib=round(torch.cuda.max_memory_reserved() / 2**30, 1) if cu else 0); tot = c = 0
    say(event='trained', minutes=round((time.time() - t1) / 60, 1)); torch.save({k: v.detach().half().cpu() for k, v in (par.items() if a.mode == 'lora' else net.state_dict().items())}, a.out + '/weights.pt')
    if a.hold != 'none':
        E = [r for r in R if r['held'] and (r['y'] == 0 or r['gen'] == a.hold_gen or r['group'] % 4 == [g for g in range(5) if g != a.hold_gen].index(r['gen']))]; top = lambda r: a.hold == 'check' and S['topic'][r['group']] == ht[r['lang']]; E = [r for r in E if r['y'] == 0 or top(r) or r['group'] // 4 % 2 == 0]; E = E[::max(1, len(E) // 60)] if a.smoke else E; t1 = time.time(); res = {}
        q = np.random.default_rng(5); texts = dict(raw=[r['text'] for r in E], norm=[r['t'] for r in E], swapped=[swap(r['text'], r['y'], r['lang'], q) for r in E])
        for name, T in texts.items():      # the swapped reading only decides on held-out topics
            use = [i for i, r in enumerate(E) if name in a.views.split(',') and (name != 'swapped' or top(r))]; res[name] = np.full(len(E), np.nan, np.float32)
            if use: res[name][use] = score(net, enc([T[i] or 'a' for i in use]), pad); say(event='view done', view=name, texts=len(use))
        np.savez_compressed(a.out + '/scores.npz', group=[r['group'] for r in E], y=[r['y'] for r in E], gen=[r['gen'] for r in E], lang=[r['lang'] for r in E], fold=[S['fold'][r['group']] for r in E], topic_held=[top(r) for r in E], **res); say(event='scored', texts=len(E), minutes=round((time.time() - t1) / 60, 1))
    say(event='END', minutes=round((time.time() - T0) / 60, 1))
if __name__ == '__main__': main()
