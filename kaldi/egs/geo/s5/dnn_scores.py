import kaldiio, numpy as np, torch, torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'
CTX, NSTATES = 5, 1632

def mlp(inp, out, hid=1024, layers=6, p=0.2):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(p)]; d = hid
    return nn.Sequential(*mods, nn.Linear(d, out))

model = mlp(40 * (2 * CTX + 1), NSTATES).to(device)
model.load_state_dict(torch.load('dnn.pt', map_location=device)); model.eval()
std = np.load('feat_std.npy')
logprior = np.log(np.load('priors.npy')).astype(np.float32)

with kaldiio.ReadHelper('scp:data/dev_fbank/feats.scp') as reader, \
     kaldiio.WriteHelper('ark,scp:dnn_dev_scores.ark,dnn_dev_scores.scp') as writer:
    for k, x in reader:
        x = (x - x.mean(0, keepdims=True)).astype(np.float32)
        T = len(x)
        xp = np.pad(x, ((CTX, CTX), (0, 0)), mode='edge') / std
        win = np.stack([xp[i:i + T] for i in range(2 * CTX + 1)], axis=1).reshape(T, -1)
        with torch.no_grad():
            lp = torch.log_softmax(model(torch.from_numpy(win).float().to(device)), 1).cpu().numpy()
        writer(k, (lp - logprior).astype(np.float32))
print('done')
