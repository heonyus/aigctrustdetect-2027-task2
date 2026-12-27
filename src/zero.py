"""Six numbers of a general language model about a text, no training; one of the candidates for Sanskrit that was not chosen (report, section 6).  python src/zero.py <model> <revision> <out.npz> [device] [only every k-th text]"""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from common import load, VIEWS
from lolo import sample
NAMES = ('curvature', 'logp', 'entropy', 'sd', 'top1', 'top10')
@torch.no_grad()
def numbers(lm, x, m):      # x, m: ids and mask, right padded; the first token is only context. The big output layer runs over 512 tokens at a time
    h = lm.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]; at = m[:, 1:].bool(); h, y = h[at], x[:, 1:][at]; v = []
    for i in range(0, len(h), 512):
        lp = torch.log_softmax(lm.lm_head(h[i:i + 512]).float(), -1); p = lp.exp(); own = lp.gather(-1, y[i:i + 512, None])[:, 0]; ent = -(p * lp).sum(-1); var = (p * (lp + ent[:, None])**2).sum(-1); v.append(torch.stack([own, ent, var, (lp > own[:, None]).sum(-1).float()], 1))
    out = []
    for q in torch.cat(v).split(at.sum(1).tolist()): own, ent, var, rank = q.T; out.append(torch.stack([(own + ent).sum() / var.sum().clamp_min(1e-6).sqrt(), own.mean(), ent.mean(), own.std(correction=0), (rank == 0).float().mean(), (rank < 10).float().mean()]))
    return torch.stack(out).cpu().numpy()
if __name__ == '__main__':
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, rev, out = sys.argv[1:4]; dev = sys.argv[4] if len(sys.argv) > 4 else 'cuda'; k = int(sys.argv[5]) if len(sys.argv) > 5 else 1; tok = AutoTokenizer.from_pretrained(name, revision=rev); lm = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16 if dev == 'cuda' else torch.float32, attn_implementation='sdpa').to(dev).eval(); t0 = time.time(); R = load(); E = [r for l in range(4) for r in sample(R, l)][::k]
    ids = [[tok.eos_token_id] + tok(VIEWS['norm'](r['text']) or 'a', add_special_tokens=False)['input_ids'][:511] for r in E]; o = np.full((len(E), len(NAMES)), np.nan, np.float32); order = np.argsort([len(i) for i in ids])[::-1]; b = 0
    while b < len(order):
        n = max(1, 4096 // len(ids[order[b]])); j = order[b:b + n]; b += n; q = len(ids[j[0]]); x = torch.full((len(j), q), tok.eos_token_id); m = torch.zeros((len(j), q), dtype=torch.long)
        for a, i in enumerate(j): x[a, :len(ids[i])] = torch.tensor(ids[i]); m[a, :len(ids[i])] = 1
        o[j] = numbers(lm, x.to(dev), m.to(dev))
    assert np.isfinite(o).all(); np.savez_compressed(out, names=NAMES, x=o, group=[r['group'] for r in E], gen=[r['gen'] for r in E], y=[r['y'] for r in E], lang=[r['lang'] for r in E], tokens=[len(i) for i in ids], letters=[len(VIEWS['norm'](r['text'])) for r in E]); print(json.dumps(dict(event='zero done', texts=len(E), minutes=round((time.time() - t0) / 60, 1))), flush=True)
