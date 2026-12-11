import jiwer

def words(s): return ' '.join(s.replace(' ', '').replace('|', ' ').split())

ref = {l.split()[0]: words(l.split(None, 1)[1]) for l in open('data/dev/text', encoding='utf-8')}
hyp = {}
for l in open('exp/dnn1/decode_dev/scoring_kaldi/penalty_2.0/6.txt', encoding='utf-8'):
    p = l.rstrip('\n').split(' ', 1)
    hyp[p[0]] = words(p[1]) if len(p) > 1 else ''
ids = sorted(ref)
R, H = [ref[i] for i in ids], [hyp.get(i, '') for i in ids]
print('WER', round(jiwer.wer(R, H), 4), 'CER', round(jiwer.cer(R, H), 4))
