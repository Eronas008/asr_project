import csv
def to_chars(t):
    t = t.strip().lower().replace('ﬁ', 'fi')
    return ' '.join('|' if c == ' ' else c for c in t)

for name in ['train', 'dev']:
    rows = csv.DictReader(open(f'data/geo/{name}.csv', encoding='utf-8'))
    with open(f'{name}_chars.txt', 'w', encoding='utf-8') as out:
        for r in rows: out.write(to_chars(r['transcript']) + '\n')
