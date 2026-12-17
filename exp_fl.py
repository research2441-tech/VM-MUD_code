"""Federated averaging baseline (devices as clients) to measure coordination overhead on IoT-23.

Uses the device-disjoint folds of repetition 0. Each round, every training device runs one local epoch
of the VM-MUD detector and the server averages the weights (sample-weighted). Records test MCC per round,
bytes exchanged and wall time, and the rounds needed to reach 95% of the centralized MCC of the same fold.
"""
import sys, os, json, time, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch, torch.nn as nn

OUT = os.path.join(RES, 'fl'); os.makedirs(OUT, exist_ok=True)
F = load_iot(); F['host'] = F.host.astype(str); feats = IOT_FEATS; T = 8; d = len(feats)
pred_dir = os.path.join(RES, 'pred_iot_device')
ROUNDS = 30
runs = [int(r) for r in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
import json as _j
ok = F[F.n_flows > 0]
mixed_caps = list(ok.groupby('capture').label.agg(lambda s: 0 < s.sum() < len(s)).loc[lambda s: s].index)
cap = F.capture.values
cent = {}; centm = {}
_z = {}
for l in open(os.path.join(RES, 'main_iot_device.jsonl')):
    r = _j.loads(l)
    if r['model'] == 'vmmud':
        cent[r['run']] = r['mcc']
for _r in runs:
    _q = np.load(os.path.join(pred_dir, f'vmmud_run{_r}.npz')); _mk = np.isin(cap[_q['te']], mixed_caps)
    centm[_r] = metrics(F.label.values[_q['te']][_mk], _q['pte'][_mk], float(_q['thr']))['mcc']
for run in runs:
    z = np.load(os.path.join(pred_dir, f'vmmud_run{run}.npz'))
    tr, va, te = z['tr'], z['va'], z['te']; mu, sd = z['mu'], z['sd']
    X = make_sequences(F, feats, T, mu, sd); y = F.label.values.astype(np.float32)
    hosts = F.host.values
    clients = [tr[hosts[tr] == h] for h in np.unique(hosts[tr])]
    seed_all(run); torch.set_num_threads(2)
    g = build_model(d, T)
    nparam = sum(p.numel() for p in g.parameters())
    pos = max(y[tr].sum(), 1); neg = max(len(tr) - y[tr].sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(np.clip(neg / pos, 0.2, 5))))
    t_start = time.time(); bytes_total = 0; reached = None
    for rd in range(1, ROUNDS + 1):
        states, weights = [], []
        for idx in clients:
            m = copy.deepcopy(g); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
            Xc = torch.tensor(X[idx]); yc = torch.tensor(y[idx]); perm = torch.randperm(len(idx))
            m.train()
            for i in range(0, len(idx), 128):
                b = perm[i:i + 128]; opt.zero_grad(); l = lossf(m(Xc[b]), yc[b]); l.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            states.append(m.state_dict()); weights.append(len(idx))
        wsum = sum(weights)
        new = {k: sum(s[k].float() * (wt / wsum) for s, wt in zip(states, weights)) for k in states[0]}
        g.load_state_dict(new); g.eval()
        bytes_total += 2 * nparam * 4 * len(clients)
        pva = predict_torch(g, X[va]); pte = predict_torch(g, X[te]); thr = best_threshold(y[va].astype(int), pva)
        mm = metrics(y[te].astype(int), pte, thr)
        mk = np.isin(cap[te], mixed_caps); mx = metrics(y[te][mk].astype(int), pte[mk], thr)
        if reached is None and mm['mcc'] >= 0.95 * cent[run]:
            reached = rd
        r = dict(run=run, round=rd, mcc=mm['mcc'], pr_auc=mm['pr_auc'], bytes=bytes_total, wall_s=time.time() - t_start,
                 clients=len(clients), params=nparam, central_mcc=cent[run], reached95=reached,
                 mixed_mcc=mx['mcc'], central_mixed_mcc=centm[run])
        with open(os.path.join(OUT, 'fedavg.jsonl'), 'a') as fh:
            fh.write(json.dumps(r) + '\n')
    # centralized upload: the training windows' minimized feature vectors, once
    up = len(tr) * d * 4
    print(json.dumps(dict(run=run, final_mcc=mm['mcc'], central=cent[run], reached95=reached, fl_bytes=bytes_total, central_upload_bytes=up,
                          clients=len(clients), params=nparam)), flush=True)
