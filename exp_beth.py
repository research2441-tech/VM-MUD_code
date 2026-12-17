"""BETH external check: unseen cloud host, benign-only training, conformal false-alarm control.

Training uses benign windows of six training-split hosts; the four validation-split hosts provide the
conformal calibration scores; the test set is the attacked host ip-10-100-1-217 plus two held-out benign
hosts per fold (four folds over the eight training-split hosts, three seeds).
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch, torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = os.path.join(RES, 'beth'); os.makedirs(OUT, exist_ok=True)
F = load_beth(); feats = BETH_FEATS; T = 6; d = len(feats)
train_hosts = sorted([h for h in F.capture.unique() if h.startswith('tra:')])
cal_hosts = sorted([h for h in F.capture.unique() if h.startswith('val:')])
attack = 'tes:ip-10-100-1-217'
ALPHA = 0.05


def forecaster(seed):
    m = build_model(d, T - 1)
    m.head = nn.Linear(32, d)
    return m


def fit_forecaster(Xtr, seed):
    seed_all(seed); torch.set_num_threads(2)
    m = forecaster(seed); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    Xi = torch.tensor(Xtr[:, :-1]); Xo = torch.tensor(Xtr[:, -1])
    for ep in range(40):
        perm = torch.randperm(len(Xi))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; opt.zero_grad()
            l = ((m.head(m.encode(Xi[b])) - Xo[b]) ** 2).mean(); l.backward(); opt.step()
    m.eval()
    return m


def score_forecaster(m, X):
    with torch.no_grad():
        r = m.head(m.encode(torch.tensor(X[:, :-1]))).numpy()
    return ((r - X[:, -1]) ** 2).mean(1)


def fit_ae(Xtr, seed):
    seed_all(seed)
    D = Xtr.shape[1] * Xtr.shape[2]
    m = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, D))
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3); Xt = torch.tensor(Xtr.reshape(len(Xtr), -1))
    for ep in range(60):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; opt.zero_grad(); l = ((m(Xt[b]) - Xt[b]) ** 2).mean(); l.backward(); opt.step()
    m.eval()
    return m


rows = []
pairs = [train_hosts[i::4] for i in range(4)]
for fold, held in enumerate(pairs):
    tr_h = [h for h in train_hosts if h not in held]
    for seed in range(3):
        trm = F.capture.isin(tr_h).values; cam = F.capture.isin(cal_hosts).values
        tem = F.capture.isin(held + [attack]).values
        mu, sd = fit_scaler(F.loc[trm, feats].values.astype(np.float32))
        X = make_sequences(F, feats, T, mu, sd); y = F.label.values
        Xtr, Xca, Xte = X[trm], X[cam], X[tem]; yte = y[tem]; hte = F.capture.values[tem]
        res = {}
        t0 = time.time(); m = IsolationForest(n_estimators=300, random_state=seed).fit(tab_view(Xtr))
        res['iforest'] = (-m.score_samples(tab_view(Xca)), -m.score_samples(tab_view(Xte)), time.time() - t0)
        t0 = time.time(); m = OneClassSVM(nu=0.05, gamma='scale').fit(tab_view(Xtr))
        res['ocsvm'] = (-m.score_samples(tab_view(Xca)), -m.score_samples(tab_view(Xte)), time.time() - t0)
        t0 = time.time(); m = fit_ae(Xtr, seed)
        with torch.no_grad():
            sc = lambda A: ((m(torch.tensor(A.reshape(len(A), -1))) - torch.tensor(A.reshape(len(A), -1))) ** 2).mean(1).numpy()
            res['autoencoder'] = (sc(Xca), sc(Xte), time.time() - t0)
        t0 = time.time(); m = fit_forecaster(Xtr, seed)
        res['vmmud_forecast'] = (score_forecaster(m, Xca), score_forecaster(m, Xte), time.time() - t0)
        for name, (sca, ste, fit_s) in res.items():
            pv = conformal_pvalues(sca, ste)
            alert = pv <= ALPHA
            ben_held = np.isin(hte, held); att = hte == attack
            r = dict(fold=fold, seed=seed, model=name, fit_s=fit_s, roc_auc=roc_auc_score(yte, ste), pr_auc=average_precision_score(yte, ste),
                     tpr_alpha=float(alert[yte == 1].mean()), fpr_heldout_benign_hosts=float(alert[ben_held].mean()),
                     fpr_attacked_host_benign=float(alert[att & (yte == 0)].mean()), n_pos=int(yte.sum()), n_test=int(len(yte)),
                     n_cal=int(len(sca)), held=held)
            rows.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            np.savez_compressed(os.path.join(OUT, f'{name}_f{fold}_s{seed}.npz'), ste=ste, sca=sca, yte=yte, hte=hte)
with open(os.path.join(OUT, 'beth.jsonl'), 'w') as fh:
    for r in rows:
        fh.write(json.dumps(r) + '\n')
