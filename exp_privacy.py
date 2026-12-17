"""Privacy experiments on IoT-23 (device-disjoint folds of repetition 0).

(i) DP-SGD training of the VM-MUD detector (window-level adjacency, per-example clipping C,
    Poisson sampling, RDP accounting, delta = 1e-5) for several target epsilons;
(ii) membership inference (loss-threshold attack) on members vs. same-distribution non-members;
(iii) the original manuscript's local per-feature Laplace perturbation at several per-window budgets.
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch, torch.nn as nn
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score

OUT = os.path.join(RES, 'privacy'); os.makedirs(OUT, exist_ok=True)
F = load_iot(); F['host'] = F.host.astype(str); feats = IOT_FEATS; T = 8; d = len(feats)
DELTA = 1e-5; C = 1.0; BS = 256; EPOCHS = 12
pred_dir = os.path.join(RES, 'pred_iot_device')


def mia(net, Xm, ym, Xn, yn):
    """Loss-threshold membership inference: AUC and best advantage (TPR - FPR)."""
    lossf = nn.BCEWithLogitsLoss(reduction='none')
    with torch.no_grad():
        lm = lossf(net(torch.tensor(Xm)), torch.tensor(ym, dtype=torch.float32)).numpy()
        ln = lossf(net(torch.tensor(Xn)), torch.tensor(yn, dtype=torch.float32)).numpy()
    s = np.concatenate([-lm, -ln]); lab = np.concatenate([np.ones(len(lm)), np.zeros(len(ln))])
    auc = roc_auc_score(lab, s)
    ts = np.quantile(s, np.linspace(0, 1, 201))
    adv = max(((-lm >= t).mean() - (-ln >= t).mean()) for t in ts)
    return float(auc), float(adv)


def train_dp(Xtr, ytr, Xva, yva, eps, seed):
    from opacus import PrivacyEngine
    from opacus.accountants.utils import get_noise_multiplier
    seed_all(seed); torch.set_num_threads(2)
    net = build_model(d, T, dp=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=True)
    pe = PrivacyEngine(accountant='rdp')
    sigma = get_noise_multiplier(target_epsilon=eps, target_delta=DELTA, sample_rate=BS / len(ds), epochs=EPOCHS, accountant='rdp')
    net, opt, dl = pe.make_private(module=net, optimizer=opt, data_loader=dl, noise_multiplier=sigma, max_grad_norm=C,
                                   poisson_sampling=True)
    pos = max(ytr.sum(), 1); neg = max(len(ytr) - ytr.sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(np.clip(neg / pos, 0.2, 5))))
    for ep in range(EPOCHS):
        net.train()
        for xb, yb in dl:
            if len(xb) == 0:
                continue
            opt.zero_grad(); l = lossf(net(xb), yb); l.backward(); opt.step()
    spent = pe.get_epsilon(DELTA)
    net.eval()
    base = net._module if hasattr(net, '_module') else net
    return base, float(sigma), float(spent)


def main():
    rows = []
    ok = F[F.n_flows > 0]
    mixed_caps = list(ok.groupby('capture').label.agg(lambda s: 0 < s.sum() < len(s)).loc[lambda s: s].index)
    cap = F.capture.values
    PD = os.path.join(OUT, 'preds'); os.makedirs(PD, exist_ok=True)
    runs = [int(r) for r in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
    eps_grid = [0.5, 1.0, 2.0, 4.0, 8.0]
    for run in runs:
        z = np.load(os.path.join(pred_dir, f'vmmud_run{run}.npz'))
        tr, va, te = z['tr'], z['va'], z['te']; mu, sd = z['mu'], z['sd']
        X = make_sequences(F, feats, T, mu, sd); y = F.label.values.astype(np.float32)
        # membership split inside the training devices: half members, half same-distribution non-members
        rs = np.random.RandomState(run); trp = rs.permutation(tr); half = len(trp) // 2
        mem, non = trp[:half], trp[half:]
        nm = min(3000, len(mem), len(non)); ms = rs.choice(mem, nm, replace=False); ns = rs.choice(non, nm, replace=False)
        configs = [('nonprivate', None)] + [('dpsgd', e) for e in eps_grid]
        for name, eps in configs:
            t0 = time.time()
            if eps is None:
                net = build_model(d, T); net, _ = train_torch(net, X[mem], y[mem], X[va], y[va], seed=run, epochs=EPOCHS, patience=EPOCHS)
                sigma, spent = 0.0, float('inf')
            else:
                net, sigma, spent = train_dp(X[mem], y[mem], X[va], y[va], eps, seed=run)
            pva = predict_torch(net, X[va]); pte = predict_torch(net, X[te])
            thr = best_threshold(y[va].astype(int), pva)
            m = metrics(y[te].astype(int), pte, thr)
            mk = np.isin(cap[te], mixed_caps); mm = metrics(y[te][mk].astype(int), pte[mk], thr)
            np.savez(os.path.join(PD, f'run{run}_{name}_{eps}.npz'), te=te, pte=pte, thr=thr)
            auc, adv = mia(net, X[ms], y[ms], X[ns], y[ns])
            r = dict(run=run, mech=name, eps_target=eps, eps_spent=spent, sigma=sigma, C=C, delta=DELTA, mia_auc=auc, mia_adv=adv,
                     train_s=time.time() - t0, mixed_mcc=mm['mcc'], mixed_pr_auc=mm['pr_auc'], mixed_ece=mm['ece'],
                     **{k: m[k] for k in ['mcc', 'f1', 'pr_auc', 'roc_auc', 'fpr', 'recall']})
            rows.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            with open(os.path.join(OUT, 'dpsgd.jsonl'), 'a') as fh:
                fh.write(json.dumps(r) + '\n')
        # original local Laplace perturbation on min-max features, per-window budget split evenly over d features
        Z = F[feats].values.astype(np.float32); lo = Z[tr].min(0); hi = Z[tr].max(0); rg = np.where(hi - lo < 1e-9, 1, hi - lo)
        for eps_w in [1.0, 4.0, 16.0, 64.0, 73.6]:
            rs2 = np.random.RandomState(100 + run)
            Fm = F.copy(); Zm = np.clip((Z - lo) / rg, 0, 1)
            Zm = Zm + rs2.laplace(0, d / eps_w, Zm.shape)  # L1 sensitivity of a d-feature window in [0,1]^d is d
            Fm[feats] = Zm
            mu2, sd2 = fit_scaler(Zm[tr]); Xl = make_sequences(Fm, feats, T, mu2, sd2)
            net = build_model(d, T); net, _ = train_torch(net, Xl[mem], y[mem], Xl[va], y[va], seed=run, epochs=EPOCHS)
            pva = predict_torch(net, Xl[va]); pte = predict_torch(net, Xl[te]); thr = best_threshold(y[va].astype(int), pva)
            m = metrics(y[te].astype(int), pte, thr)
            mk = np.isin(cap[te], mixed_caps); mm = metrics(y[te][mk].astype(int), pte[mk], thr)
            r = dict(run=run, mech='local_laplace', eps_window=eps_w, mixed_mcc=mm['mcc'], mixed_pr_auc=mm['pr_auc'], **{k: m[k] for k in ['mcc', 'f1', 'pr_auc', 'roc_auc', 'fpr', 'recall']})
            print(json.dumps(r), flush=True)
            with open(os.path.join(OUT, 'local.jsonl'), 'a') as fh:
                fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
