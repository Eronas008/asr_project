import json, torch, jiwer, multiprocessing as mp
import torch.nn.functional as F
import decode_worker as dw
from lmdecode import CharLM, tok

ALPHA, BETA, BEAM, N = 0.8, 1.0, 64, 16
vocab = json.load(open('vocab.json', encoding='utf-8'))

def ctc_ll(lp, text):                                  # log P(text | audio), summed over alignments
    ids = [vocab[c] for c in text if c in vocab]
    if not ids: return -1e9
    nll = F.ctc_loss(torch.from_numpy(lp).unsqueeze(1), torch.tensor([ids]),
                     torch.tensor([len(lp)]), torch.tensor([len(ids)]),
                     blank=0, reduction='sum', zero_infinity=False).item()
    return -nll if nll == nll and nll != float('inf') else -1e9

def lm_score(lm, text):                                # same quantity the beam search adds up
    h, total = ('<s>',), 0.0
    for c in text:
        t = tok(c); total += lm.logp(h[-(lm.n - 1):], t); h += (t,)
    return total + lm.logp(h[-(lm.n - 1):], '</s>')

if __name__ == '__main__':
    a = torch.load('dev_lp_sp_s1.pt', weights_only=False)
    b = torch.load('dev_lp_sp_s2.pt', weights_only=False)
    refs = [t for _, t in torch.load('items.pt')['dev']]
    lm = CharLM('ngrams/char8.arpa')

    with mp.get_context('spawn').Pool(8, initializer=dw.init, initargs=('ngrams/char8.arpa',)) as pool:
        na = pool.map(dw.work_nbest, [(lp, ALPHA, BETA, BEAM, N) for lp in a], chunksize=8)
        nb = pool.map(dw.work_nbest, [(lp, ALPHA, BETA, BEAM, N) for lp in b], chunksize=8)
    cands = [list(dict.fromkeys(x + y)) for x, y in zip(na, nb)]       # union of both lists

    feats = [[(ctc_ll(a[i], c), ctc_ll(b[i], c), lm_score(lm, c), len(c)) for c in cs]
             for i, cs in enumerate(cands)]
    torch.save((cands, feats), 'ens_cands.pt')

    for name, (w1, w2) in [('s1', (1, 0)), ('s2', (0, 1)), ('ens', (.5, .5))]:
        for alpha in [0.8, 1.0, 1.3]:
            for beta in [1.0, 1.5]:
                hyps = []
                for cs, fs in zip(cands, feats):
                    j = max(range(len(cs)), key=lambda k: w1 * fs[k][0] + w2 * fs[k][1]
                            + alpha * fs[k][2] + beta * fs[k][3])
                    hyps.append(cs[j])
                print(name, alpha, beta, 'CER', round(jiwer.cer(refs, hyps), 4),
                      'WER', round(jiwer.wer(refs, hyps), 4), flush=True)
