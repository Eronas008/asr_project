import kaldiio

for name in ['train', 'dev']:
    feats = kaldiio.load_scp(f'data/{name}_fbank/feats.scp')
    lab = {l.split()[0]: len(l.split()) - 1 for l in open(f'pdf_{name}.txt')}
    bad, n = 0, 0
    for k in feats:
        n += 1
        T = feats[k].shape[0]
        if lab.get(k) != T:
            bad += 1
            if bad <= 3: print('mismatch', k, 'feats', T, 'labels', lab.get(k))
    print(name, n, 'utterances,', bad, 'mismatches, feature dim', feats[k].shape[1])
