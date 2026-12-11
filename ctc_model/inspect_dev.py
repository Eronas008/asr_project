import random, torch, jiwer
from model import Net, vocab, items, greedy, device, DS

ck = torch.load('best.pt', map_location=device)
model = Net(len(vocab)).to(device)
model.load_state_dict(ck['model']); model.eval()

ds, rows = DS(items['dev'], False), []
with torch.no_grad():
    for i in range(len(ds)):
        f, _, ref = ds[i]
        lp, ol = model(f.unsqueeze(0).to(device), torch.tensor([len(f)]))
        hyp = greedy(lp[0, :ol[0]].cpu())
        rows.append((items['dev'][i][0], ref, hyp, jiwer.cer(ref, hyp)))

with open('dev_outputs.tsv', 'w', encoding='utf-8') as out:      # full results to read or search
    for r in rows: out.write('\t'.join([r[0], r[1], r[2], f'{r[3]:.3f}']) + '\n')

def show(title, subset):
    print(f'\n=== {title} ===')
    for name, ref, hyp, c in subset:
        print(f'{name}  CER {c:.2f}\n  REF: {ref}\n  HYP: {hyp}')

random.seed(0)
show('random sample', random.sample(rows, 12))
srt = sorted(rows, key=lambda r: r[3])
show('best', srt[:5]); show('worst', srt[-5:])
