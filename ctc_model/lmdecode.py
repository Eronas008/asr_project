import math, os, json, torch, numpy as np
from collections import defaultdict
from functools import lru_cache

LN10 = math.log(10); NEG = -1e30
def lse(a, b):
    if a < b: a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))

def load_arpa(path):
    lm, order, section = {}, 0, 0
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if line.startswith('\\') and line.endswith('-grams:'):
            section = int(line[1]); order = max(order, section); continue
        if not line or line.startswith('\\') or '=' in line or section == 0: continue
        parts = line.split()
        lp = float(parts[0]) * LN10
        ng = tuple(parts[1:1 + section])
        bo = float(parts[1 + section]) * LN10 if len(parts) > 1 + section else 0.0
        lm[ng] = (lp, bo)
    return lm, order

class CharLM:
    def __init__(self, path):
        self.lm, self.n = load_arpa(path)
    @lru_cache(maxsize=500000)
    def logp(self, hist, c):                     # log P(c | hist), with back-off
        score = 0.0
        while True:
            key = hist + (c,)
            if key in self.lm: return score + self.lm[key][0]
            if not hist: return score - 20.0     # unknown character
            score += self.lm.get(hist, (0, 0.0))[1]
            hist = hist[1:]

def tok(c): return '|' if c == ' ' else c

def beam_decode(lp, inv, lm, alpha=0.5, beta=0.5, beam=64, thresh=-8.0, nbest=1):
    def hist(prefix):
        t = ('<s>',) + tuple(tok(inv[c]) for c in prefix)
        return t[-(lm.n - 1):]
    beams = {(): (0.0, NEG)}                      # prefix -> (log p_blank, log p_nonblank)
    for row in lp:
        cands = [c for c in range(1, len(row)) if row[c] > thresh]
        nxt = defaultdict(lambda: [NEG, NEG])
        for pre, (pb, pnb) in beams.items():
            tot = lse(pb, pnb)
            nxt[pre][0] = lse(nxt[pre][0], tot + row[0])                 # blank
            last = pre[-1] if pre else None
            for c in cands:
                bonus = alpha * lm.logp(hist(pre), tok(inv[c])) + beta   # LM weight + length bonus
                new = pre + (c,)
                if c == last:
                    nxt[pre][1] = lse(nxt[pre][1], pnb + row[c])         # repeat collapses
                    nxt[new][1] = lse(nxt[new][1], pb + row[c] + bonus)  # real repeat after a blank
                else:
                    nxt[new][1] = lse(nxt[new][1], tot + row[c] + bonus)
        top = sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam]
        beams = {k: tuple(v) for k, v in top}
        ranked = sorted(beams.items(),
                    key=lambda kv: -(lse(*kv[1]) + alpha * lm.logp(hist(kv[0]), '</s>')))
        if nbest == 1:
            return ''.join(inv[c] for c in ranked[0][0])
        return [''.join(inv[c] for c in p) for p, _ in ranked[:nbest]]

if __name__ == '__main__':
    import jiwer
    vocab = json.load(open('vocab.json', encoding='utf-8')); inv = {i: c for c, i in vocab.items()}
    lm = CharLM('ngrams/char8.arpa')
    all_lp = torch.load(os.environ.get('LP', 'dev_logprobs.pt'), weights_only=False)
    refs = [t for _, t in torch.load('items.pt')['dev']]
    for alpha in [0.8, 1.3]:
        for beta in [0.5, 1.0, 1.5, 2.0]:
            hyps = [beam_decode(lp, inv, lm, alpha, beta) for lp in all_lp]   # subset to tune fast
            print(alpha, beta, 'CER', round(jiwer.cer(refs, hyps), 3), 'WER', round(jiwer.wer(refs, hyps), 3), flush=True)
