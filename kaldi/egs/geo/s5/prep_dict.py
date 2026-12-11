import os

ASCII = {'ĉ': 'cx', 'ĝ': 'gx', 'ĥ': 'hx', 'ĵ': 'jx', 'ŝ': 'sx', 'ŭ': 'ux', '|': 'SPC',
         '«': 'lq', '»': 'rq'}

def phone(w): return ASCII.get(w, w)

chars = set()
for name in ['train', 'dev']:
    for line in open(f'data/{name}/text', encoding='utf-8'):
        chars.update(line.split()[1:])                    # the tokens after the utterance ID

d = 'data/local/dict'
os.makedirs(d, exist_ok=True)
with open(f'{d}/lexicon.txt', 'w', encoding='utf-8') as f:
    f.write('<UNK> spn\n')
    for w in sorted(chars): f.write(f'{w} {phone(w)}\n')
with open(f'{d}/nonsilence_phones.txt', 'w') as f:
    for w in sorted(chars): f.write(phone(w) + '\n')
open(f'{d}/silence_phones.txt', 'w').write('SIL\nspn\n')
open(f'{d}/optional_silence.txt', 'w').write('SIL\n')
open(f'{d}/extra_questions.txt', 'w').close()             # empty file
print(len(chars), 'symbols:', ' '.join(sorted(chars)))
