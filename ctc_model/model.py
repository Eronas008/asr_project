import json, time, torch, torch.nn as nn, torchaudio, jiwer
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device)

# ---------- data ----------
vocab = json.load(open('vocab.json', encoding='utf-8'))       # char -> id (0 = CTC blank)
inv = {i: c for c, i in vocab.items()}
items = torch.load(os.environ.get('ITEMS', 'items.pt'))

class DS(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.fm = torchaudio.transforms.FrequencyMasking(15)
        self.tm = torchaudio.transforms.TimeMasking(40)
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, text = self.items[i]
        f = torch.load(path)                                  # (80, T)
        f = (f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-5)
        if self.train:                                        # SpecAugment
            f = self.tm(self.tm(self.fm(self.fm(f))))
        ids = torch.tensor([vocab[c] for c in text if c in vocab])
        return f.T, ids, text                                 # (T, 80)

def collate(batch):
    x = pad_sequence([b[0] for b in batch], batch_first=True)
    xl = torch.tensor([len(b[0]) for b in batch])
    y = torch.cat([b[1] for b in batch])
    yl = torch.tensor([len(b[1]) for b in batch])
    return x, xl, y, yl, [b[2] for b in batch]

train_loader = torch.utils.data.DataLoader(DS(items['train'], True), batch_size=32,
                                           shuffle=True, collate_fn=collate, num_workers=4)
dev_loader = torch.utils.data.DataLoader(DS(items['dev'], False), batch_size=32,
                                         shuffle=False, collate_fn=collate, num_workers=4)

# ---------- model ----------
class Net(nn.Module):
    def __init__(self, V, n_mels=80, hid=320, layers=4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU())
        self.proj = nn.Linear(32 * (n_mels // 4), hid)
        self.rnn = nn.LSTM(hid, hid, layers, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hid, V + 1)                  # +1 for the blank
    def forward(self, x, lens):                               # x: (B, T, 80)
        x = self.conv(x.unsqueeze(1))                         # (B, 32, T/4, 20)
        B, C, T, F = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(B, T, C * F))
        lens = ((lens - 1) // 2) // 2 + 1                     # length after two stride-2 convs
        x = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = self.rnn(x)
        x, _ = pad_packed_sequence(x, batch_first=True)
        return self.out(x).log_softmax(-1), lens

def greedy(lp):                                               # lp: (T, V+1) for one utterance
    out, prev = [], 0
    for i in lp.argmax(-1).tolist():
        if i != prev and i != 0: out.append(inv[i])
        prev = i
    return ''.join(out)

@torch.no_grad()
def evaluate(model):
    model.eval(); refs, hyps = [], []
    for x, xl, y, yl, texts in dev_loader:
        lp, ol = model(x.to(device), xl)
        for b in range(len(texts)):
            hyps.append(greedy(lp[b, :ol[b]].cpu()))
            refs.append(texts[b])
    return jiwer.cer(refs, hyps), jiwer.wer(refs, hyps)

# ---------- training ----------
if __name__=="__main__":
    torch.manual_seed(int(os.environ.get('SEED', 0)))
    EPOCHS = int(os.environ.get('EPOCHS', 60))
    model = Net(len(vocab)).to(device)
    print('parameters:', sum(p.numel() for p in model.parameters()) / 1e6, 'M')
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3,
                                                total_steps=EPOCHS * len(train_loader), pct_start=0.15)
    best = 1e9
    for epoch in range(EPOCHS):
        model.train(); t0, tot = time.time(), 0.0
        for x, xl, y, yl, _ in train_loader:
            lp, ol = model(x.to(device), xl)
            loss = ctc(lp.transpose(0, 1).float(), y, ol, yl)     # CTC wants (T, B, V+1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item()
        cer, wer = evaluate(model)
        print(f'epoch {epoch+1:3d} | loss {tot/len(train_loader):.3f} | dev CER {cer:.3f} WER {wer:.3f} '
              f'| {time.time()-t0:.0f}s', flush=True)
        if cer < best:
            best = cer
            torch.save({'model': model.state_dict(), 'vocab': vocab}, os.environ.get('CKPT', 'best.pt'))
