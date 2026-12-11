import csv, json, os, torch, torchaudio, multiprocessing as mp

DATA = os.path.abspath('data')                      # folder containing train.csv, dev.csv and geo/
FEATS = os.path.abspath('feats'); os.makedirs(FEATS, exist_ok=True)
_mel = None

def featurize(item):
    global _mel
    torch.set_num_threads(1)
    if _mel is None:                                 # created once per worker, not before forking
        _mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, win_length=400,
                                                    hop_length=160, n_mels=80)
    path, _ = item
    out = os.path.join(FEATS, os.path.basename(path).replace('.wav', '.pt'))
    if not os.path.exists(out):
        wav, sr = torchaudio.load(os.path.join(DATA, path))
        wav = wav.mean(0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        torch.save(torch.log(_mel(wav)[0] + 1e-6), out)
    return out

def read_csv(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as f:
        return [(r['file'], r['transcript'].strip().lower().replace('ﬁ', 'fi'))
                for r in csv.DictReader(f)]

if __name__ == '__main__':
    train, dev = read_csv('geo/train.csv'), read_csv('geo/dev.csv')
    chars = sorted(set(''.join(t for _, t in train)))
    json.dump({c: i + 1 for i, c in enumerate(chars)}, open('vocab.json', 'w'), ensure_ascii=False)

    ctx = mp.get_context('spawn')
    with ctx.Pool(8) as pool:
        out = {}
        for name, data in [('train', train), ('dev', dev)]:
            res = []
            for i, f in enumerate(pool.imap(featurize, data, chunksize=16)):
                res.append(f)
                #if i % 500 == 0: print(name, i, flush=True)       # progress
            out[name] = [(f, t) for f, (_, t) in zip(res, data)]
    torch.save(out, 'items.pt')
