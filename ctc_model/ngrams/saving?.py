# in inspect_dev.py style code, after loading the model
all_lp = []
with torch.no_grad():
    for i in range(len(ds)):
        f, _, ref = ds[i]
        lp, ol = model(f.unsqueeze(0).to(device), torch.tensor([len(f)]))
        all_lp.append(lp[0, :ol[0]].cpu().numpy())
torch.save(all_lp, 'dev_logprobs.pt')
