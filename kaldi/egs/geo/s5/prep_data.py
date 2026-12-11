import csv, os

DATA = '/work/courses/T/S/89/5150/general/data/geo_ASR_challenge_2026/'            # contains train.csv, dev.csv and geo/

def chars(t):
    t = t.strip().lower().replace('ﬁ', 'fi')
    return ' '.join('|' if c == ' ' else c for c in t)

for name in ['train', 'dev']:
    rows = list(csv.DictReader(open(os.path.join(DATA, f'geo/{name}.csv'), encoding='utf-8')))
    out = f'data/{name}'
    os.makedirs(out, exist_ok=True)
    items = []
    for r in rows:
        utt = os.path.basename(r['file']).replace('.wav', '')       # e.g. train_0
        wav = os.path.abspath(os.path.join(DATA, r['file']))
        assert os.path.exists(wav), wav
        items.append((utt, wav, chars(r['transcript'])))
    items.sort(key=lambda x: x[0])                                  # Kaldi needs sorted order
    with open(f'{out}/wav.scp', 'w') as a, open(f'{out}/text', 'w', encoding='utf-8') as b, \
         open(f'{out}/utt2spk', 'w') as c:
        for utt, wav, txt in items:
            a.write(f'{utt} {wav}\n')
            b.write(f'{utt} {txt}\n')
            c.write(f'{utt} {utt}\n')
    print(name, len(items), 'utterances')
