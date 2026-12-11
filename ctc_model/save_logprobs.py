import torch
import os
from model import Net, vocab, items, device, DS

# load the trained model
ck = torch.load(os.environ.get('CKPT', 'best.pt'), map_location=device)
model = Net(len(vocab)).to(device)
model.load_state_dict(ck['model'])
model.eval()

# run it on every dev utterance and keep the log-probabilities
ds = DS(items['dev'], False)
all_lp = []
with torch.no_grad():
    for i in range(len(ds)):
        f, _, ref = ds[i]
        lp, ol = model(f.unsqueeze(0).to(device), torch.tensor([len(f)]))
        all_lp.append(lp[0, :ol[0]].cpu().numpy())

torch.save(all_lp, os.environ.get('OUT', 'dev_logprobs.pt'))
print('saved', len(all_lp), 'utterances')
