import os, torch, torchaudio, multiprocessing as mp
from preprocessing import DATA, FEATS, read_csv

_mel = None
def sp_feats(args):
    global _mel
    torch.set_num_threads(1)
    if _mel is None:
        _mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, win_length=400,
                                                    hop_length=160, n_mels=80)
    path, factor = args
    name = os.path.basename(path).replace('.wav', '')
    out = os.path.join(FEATS, f'{name}_sp{factor}.pt')
    if not os.path.exists(out):
        wav, sr = torchaudio.load(os.path.join(DATA, path))
        wav = wav.mean(0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        # treat the signal as if sampled at 16000*factor, then resample to 16000
        wav = torchaudio.functional.resample(wav, int(16000 * factor), 16000)
        tmp = out + '.tmp'
        torch.save(torch.log(_mel(wav)[0] + 1e-6), tmp)
        os.replace(tmp, out)
    return out

if __name__ == '__main__':
    train = read_csv('geo/train.csv')
    base = torch.load('items.pt')
    factors = (0.9, 1.1)
    jobs = [(f, fac) for fac in factors for f, _ in train]
    texts = [t for fac in factors for _, t in train]
    with mp.get_context('spawn').Pool(8) as pool:
        outs = pool.map(sp_feats, jobs, chunksize=16)
    base['train'] = base['train'] + list(zip(outs, texts))
    torch.save(base, 'items_sp.pt')
    print('train items:', len(base['train']), '| dev items:', len(base['dev']))
