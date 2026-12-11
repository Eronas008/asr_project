import kaldiio, numpy as np, torch, torch.nn as nn, time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device,flush=True)
CTX, NSTATES = 5, 1632

def load(name):
    labs = {}
    for l in open(f'pdf_{name}.txt'):
        p = l.split(); labs[p[0]] = np.array(p[1:], dtype=np.int64)
    feats, ys = [], []
    with kaldiio.ReadHelper(f'scp:data/{name}_fbank/feats.scp') as reader:
        for k, x in reader:
            if k not in labs: continue                      # e.g. dev_146
            assert len(labs[k]) == len(x), k
            feats.append((x - x.mean(0, keepdims=True)).astype(np.float32))   # per-utterance mean norm
            ys.append(labs[k])
    return feats, ys

def build(feats, ys, std):
    X, pos, off = [], [], 0
    for x in feats:                                         # repeat the edge frames so every frame has 11 neighbours
        xp = np.pad(x, ((CTX, CTX), (0, 0)), mode='edge')
        X.append(xp / std); pos.append(np.arange(len(x)) + off + CTX); off += len(xp)
    t = lambda a: torch.from_numpy(np.concatenate(a)).to(device)
    return t(X).float(), t(pos), t(ys)

tr_f, tr_y = load('train'); dv_f, dv_y = load('dev')
std = np.concatenate(tr_f).std(0, keepdims=True) + 1e-5
Xtr, Ptr, Ytr = build(tr_f, tr_y, std)
Xdv, Pdv, Ydv = build(dv_f, dv_y, std)
print('train frames', len(Ytr), '| dev frames', len(Ydv), flush=True)

# state priors, needed later to turn posteriors into likelihoods for the decoder
counts = torch.bincount(Ytr, minlength=NSTATES).float().cpu().numpy() + 1.0
np.save('priors.npy', counts / counts.sum()); np.save('feat_std.npy', std)

offs = torch.arange(-CTX, CTX + 1, device=device)
def get(X, P, Y, idx):
    return X[P[idx][:, None] + offs].reshape(len(idx), -1), Y[idx]

def mlp(inp, out, hid=1024, layers=6, p=0.2):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(p)]; d = hid
    return nn.Sequential(*mods, nn.Linear(d, out))

model = mlp(40 * (2 * CTX + 1), NSTATES).to(device)
print('parameters:', sum(p.numel() for p in model.parameters()) / 1e6, 'M', flush=True)

EPOCHS, BS = 20, 1024
steps = (len(Ytr) // BS) * EPOCHS
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
lossf = nn.CrossEntropyLoss()

@torch.no_grad()
def dev_acc():
    model.eval(); ok = 0
    for i in range(0, len(Ydv), 8192):
        idx = torch.arange(i, min(i + 8192, len(Ydv)), device=device)
        x, y = get(Xdv, Pdv, Ydv, idx)
        ok += (model(x).argmax(1) == y).sum().item()
    return ok / len(Ydv)

best = 0
for ep in range(EPOCHS):
    model.train(); t0, tot, n = time.time(), 0.0, 0
    perm = torch.randperm(len(Ytr), device=device)
    for i in range(0, len(perm) - BS + 1, BS):
        x, y = get(Xtr, Ptr, Ytr, perm[i:i + BS])
        loss = lossf(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item(); n += 1
    acc = dev_acc()
    print(f'epoch {ep+1:2d} | train loss {tot/n:.3f} | dev frame acc {acc:.3f} | {time.time()-t0:.0f}s', flush=True)
    if acc > best:
        best = acc; torch.save(model.state_dict(), 'dnn.pt')
