"""Main benchmark: identical splits for every model, 10 runs per protocol.

Usage: python exp_main.py <dataset: iot|malmem> <protocol: device|time|random|family> [models comma-separated]
Writes one JSON line per (run, model) to RES/main_<dataset>_<protocol>.jsonl and keeps the
VM-MUD predictions and weights for the gate, explanation and replay stages.
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *

DS, PROT = sys.argv[1], sys.argv[2]
MODELS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['lr', 'rf', 'xgb', 'lgbm', 'mlp', 'lstm', 'transformer', 'vmmud_v1', 'vmmud']
REPS = int(os.environ.get('REPS', 2))
out_path = os.path.join(RES, f'main_{DS}_{PROT}.jsonl')
pred_dir = os.path.join(RES, f'pred_{DS}_{PROT}'); os.makedirs(pred_dir, exist_ok=True)


def splits_iot(F, prot, rep):
    """Yield (train_idx, val_idx, test_idx) over target windows that contain traffic."""
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    ok = np.where(F.n_flows.values > 0)[0]
    y = F.label.values[ok]; g = F.host.values[ok]
    if prot == 'device':
        sgk = StratifiedGroupKFold(5, shuffle=True, random_state=100 + rep)
        for tr, te in sgk.split(ok, y, g):
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=200 + rep)
            for a, b in inner.split(tr, y[tr], g[tr]):
                if 0 < y[tr][b].sum() < len(b):
                    break
            yield ok[tr[a]], ok[tr[b]], ok[te]
    elif prot == 'time':
        rs = np.random.RandomState(rep)
        for k in range(5):
            tr, va, te = [], [], []
            for cap, sub in F.iloc[ok].groupby('capture'):
                idx = sub.index.values; n = len(idx)
                # rolling origin: test block shifts with k inside the last 50% of each capture
                cut = int(n * (0.5 + 0.1 * k)); vcut = int(cut * 0.85)
                tr += list(idx[:vcut]); va += list(idx[vcut:cut]); te += list(idx[cut:min(n, cut + int(n * 0.1) + 1)])
            yield np.array(tr), np.array(va), np.array(te)
    elif prot == 'random':
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(5, shuffle=True, random_state=300 + rep)
        for tr, te in skf.split(ok, y):
            a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=rep)
            yield ok[a], ok[b], ok[te]


def splits_malmem(D, prot, rep):
    from sklearn.model_selection import StratifiedKFold, train_test_split, KFold
    y = D.label.values; fam = D.family.values; cat = D.category.values
    if prot == 'family':
        rs = np.random.RandomState(500 + rep)
        cats = ['Ransomware', 'Spyware', 'Trojan']
        perm = {c: rs.permutation(sorted(set(fam[cat == c]))) for c in cats}
        ben = np.where(y == 0)[0]; rs.shuffle(ben); ben_folds = np.array_split(ben, 5)
        for k in range(5):
            test_f = {perm[c][k] for c in cats}
            val_f = {perm[c][(k + 1) % 5] for c in cats}
            te_m = np.where(np.isin(fam, list(test_f)))[0]
            va_m = np.where(np.isin(fam, list(val_f)))[0]
            tr_m = np.where((y == 1) & ~np.isin(fam, list(test_f | val_f)))[0]
            ben_te = ben_folds[k]; ben_va = ben_folds[(k + 1) % 5][: len(ben_folds[(k + 1) % 5]) // 2]
            ben_tr = np.setdiff1d(ben, np.concatenate([ben_te, ben_va]))
            yield np.concatenate([tr_m, ben_tr]), np.concatenate([va_m, ben_va]), np.concatenate([te_m, ben_te])
    else:
        skf = StratifiedKFold(5, shuffle=True, random_state=300 + rep)
        idx = np.arange(len(y))
        for tr, te in skf.split(idx, y):
            a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=rep)
            yield a, b, te


def main():
    if DS == 'iot':
        F = load_iot(); feats = IOT_FEATS; T = 8
        F['host'] = F['host'].astype(str)
        splitter = lambda rep: splits_iot(F, PROT, rep)
        Zall = F[feats].values.astype(np.float32)
    else:
        D, feats, ndup = load_malmem(); T = 1
        F = D; splitter = lambda rep: splits_malmem(D, PROT, rep)
        Zall = D[feats].values.astype(np.float32)
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l); done.add((r['run'], r['model']))
    run = 0
    for rep in range(REPS):
        for tr, va, te in splitter(rep):
            mu, sd = fit_scaler(Zall[tr])
            if DS == 'iot':
                Xall = make_sequences(F, feats, T, mu, sd)
            else:
                Xall = np.clip((Zall - mu) / sd, -6, 6)[:, None, :]
            y = F.label.values.astype(np.float32)
            Xtr, Xva, Xte = Xall[tr], Xall[va], Xall[te]; ytr, yva, yte = y[tr], y[va], y[te]
            for m in MODELS:
                if (run, m) in done:
                    continue
                t0 = time.time(); ep = None
                if m in ('lr', 'rf', 'xgb', 'lgbm'):
                    mdl = fit_tabular(m, tab_view(Xtr), ytr.astype(int), seed=rep)
                    pva = mdl.predict_proba(tab_view(Xva))[:, 1]; t1 = time.time()
                    pte = mdl.predict_proba(tab_view(Xte))[:, 1]
                else:
                    d = Xtr.shape[2]
                    if m == 'vmmud':
                        net = build_model(d, T)
                        xtr, xva, xte = Xtr, Xva, Xte
                    elif m.startswith('abl_'):
                        flags = dict(use_cnn='nocnn' not in m, use_lstm='nolstm' not in m, use_attn='noattn' not in m)
                        if m == 'abl_T1':
                            xtr, xva, xte = Xtr[:, -1:], Xva[:, -1:], Xte[:, -1:]; net = build_model(d, 1)
                        else:
                            xtr, xva, xte = Xtr, Xva, Xte; net = build_model(d, T, **flags)
                    elif m == 'vmmud_v1':
                        # original manuscript pipeline: min-max scaling and per-feature Laplace noise, eps = 3.2, sensitivity 1
                        lo = Zall[tr].min(0); hi = Zall[tr].max(0); rng_ = np.where(hi - lo < 1e-9, 1, hi - lo)
                        def mm_(idx):
                            Z = np.clip((Zall[idx] - lo) / rng_, 0, 1)
                            return Z
                        rs = np.random.RandomState(rep)
                        if DS == 'iot':
                            Fm = F.copy(); Fm[feats] = np.clip((Zall - lo) / rng_, 0, 1)
                            Xm = make_sequences(Fm, feats, T)
                        else:
                            Xm = np.clip((Zall - lo) / rng_, 0, 1)[:, None, :].astype(np.float32)
                        Xm = (Xm + rs.laplace(0, 1 / 3.2, Xm.shape)).astype(np.float32)
                        xtr, xva, xte = Xm[tr], Xm[va], Xm[te]
                        net = build_model(d, T)
                    else:
                        net = build_seq_baseline(m, d, T); xtr, xva, xte = Xtr, Xva, Xte
                    net, ep = train_torch(net, xtr, ytr, xva, yva, seed=rep * 10 + run)
                    pva = predict_torch(net, xva); t1 = time.time(); pte = predict_torch(net, xte)
                    if m == 'vmmud' or m.startswith('abl_'):
                        import torch
                        torch.save(net.state_dict(), os.path.join(pred_dir, f'{m}_run{run}.pt'))
                thr = best_threshold(yva.astype(int), pva)
                t2 = time.time()
                res = metrics(yte.astype(int), pte, thr)
                res.update(run=run, rep=rep, model=m, thr=thr, epochs=ep, fit_s=t1 - t0, pred_ms_per_window=1000 * (t2 - t1) / max(len(te), 1),
                           n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)))
                with open(out_path, 'a') as fh:
                    fh.write(json.dumps(res) + '\n')
                np.savez_compressed(os.path.join(pred_dir, f'{m}_run{run}.npz'), te=te, va=va, tr=tr, pte=pte, pva=pva, thr=thr, mu=mu, sd=sd)
                print(DS, PROT, run, m, f"mcc={res['mcc']:.3f} pr_auc={res['pr_auc']:.3f} ep={ep} {t1 - t0:.1f}s", flush=True)
            run += 1


if __name__ == '__main__':
    main()
