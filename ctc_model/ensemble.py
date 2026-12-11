import torch, json, numpy as np, jiwer

vocab = json.load(open('vocab.json', encoding='utf-8'))
inv = {i: c for c, i in vocab.items()}
a = torch.load('dev_lp_sp_s1.pt', weights_only=False)
b = torch.load('dev_lp_sp_s2.pt', weights_only=False)
refs = [t for _, t in torch.load('items.pt')['dev']]

def greedy(lp):
    out, prev = [], 0
    for i in lp.argmax(-1).tolist():
        if i != prev and i != 0: out.append(inv[i])
        prev = i
    return ''.join(out)

ens = [np.log((np.exp(x) + np.exp(y)) / 2 + 1e-12).astype(np.float32) for x, y in zip(a, b)]

for name, lps in [('s1', a), ('s2', b), ('ens', ens)]:
    hyps = [greedy(lp) for lp in lps]
    print(name, 'greedy CER', round(jiwer.cer(refs, hyps), 4), 'WER', round(jiwer.wer(refs, hyps), 4))

torch.save(ens, 'dev_lp_ens.pt')
