"""Summaries and significance tests for the main benchmark files.

IoT-23 runs are scored on the mixed-device subset (primary) and pooled; CIC-MalMem-2022 runs on all test records.
Corrected resampled t-test (Nadeau and Bengio) on paired runs, Holm adjustment within each protocol family,
Wilcoxon signed-rank as a non-parametric check."""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *

OUT = os.path.join(RES, 'analysis'); os.makedirs(OUT, exist_ok=True)
NAMES = {'lr': 'Logistic regression', 'rf': 'Random forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'lstm': 'LSTM',
         'transformer': 'Transformer', 'vmmud_v1': 'VM-MUD v1 (original)', 'vmmud': 'VM-MUD (revised)',
         'abl_noattn': 'without attention', 'abl_nocnn': 'without convolution', 'abl_nolstm': 'without BiLSTM', 'abl_T1': 'without context (T = 1)'}


def per_run(ds, prot):
    path = os.path.join(RES, f'main_{ds}_{prot}.jsonl')
    if not os.path.exists(path):
        return None
    if ds == 'iot':
        F = load_iot(); ok = F[F.n_flows > 0]
        mixed_caps = set(ok.groupby('capture').label.agg(lambda s: 0 < s.sum() < len(s)).loc[lambda s: s].index)
        lab = F.label.values; cap = F.capture.values
    else:
        D, _, _ = load_malmem(); lab = D.label.values
    rows = []
    pdir = os.path.join(RES, f'pred_{ds}_{prot}')
    for l in open(path):
        r = json.loads(l)
        z = np.load(os.path.join(pdir, f"{r['model']}_run{r['run']}.npz"))
        te, p, thr = z['te'], z['pte'], float(z['thr']); y = lab[te]
        base = dict(run=r['run'], model=r['model'], n_tr=r['n_train'], n_te=r['n_test'], fit_s=r['fit_s'], ms=r['pred_ms_per_window'])
        if ds == 'iot':
            mk = np.isin(cap[te], list(mixed_caps))
            m = metrics(y[mk], p[mk], thr); mp = metrics(y, p, thr)
            base.update({k: m[k] for k in ['mcc', 'f1', 'recall', 'fpr', 'pr_auc', 'roc_auc', 'ece', 'brier', 'bacc']})
            base.update(pooled_mcc=mp['mcc'], pooled_pr_auc=mp['pr_auc'], n_eval=int(mk.sum()), n_te_eval=int(mk.sum()))
        else:
            m = metrics(y, p, thr)
            base.update({k: m[k] for k in ['mcc', 'f1', 'recall', 'fpr', 'pr_auc', 'roc_auc', 'ece', 'brier', 'bacc']})
            base.update(n_eval=len(te))
        rows.append(base)
    return pd.DataFrame(rows)


def corrected_t(a, b, n_te, n_tr):
    d = np.asarray(a) - np.asarray(b); J = len(d)
    s2 = d.var(ddof=1)
    if s2 == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * s2)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


def summarize(D, ref='vmmud', models=None):
    models = models or list(D.model.unique())
    out = []
    for m in models:
        g = D[D.model == m].sort_values('run')
        if g.empty:
            continue
        row = dict(model=m, name=NAMES.get(m, m), n_runs=len(g))
        for k in ['mcc', 'pr_auc', 'roc_auc', 'f1', 'recall', 'fpr', 'ece', 'brier', 'pooled_mcc']:
            if k in g:
                v = g[k].values.astype(float)
                row[k] = float(np.nanmean(v)); row[k + '_sd'] = float(np.nanstd(v, ddof=1))
                hw = stats.t.ppf(0.975, len(v) - 1) * np.nanstd(v, ddof=1) / np.sqrt(len(v))
                row[k + '_ci'] = [row[k] - hw, row[k] + hw]
        out.append(row)
    S = pd.DataFrame(out)
    # tests vs reference on MCC
    r = D[D.model == ref].sort_values('run')
    tests = []
    for m in models:
        if m == ref:
            continue
        g = D[D.model == m].sort_values('run')
        if len(g) != len(r):
            continue
        n_te = r.n_te.mean(); n_tr = r.n_tr.mean()
        t, p = corrected_t(g.mcc.values, r.mcc.values, n_te, n_tr)
        try:
            w = float(stats.wilcoxon(g.mcc.values, r.mcc.values).pvalue)
        except ValueError:
            w = 1.0
        diff = float((g.mcc.values - r.mcc.values).mean())
        d = g.mcc.values - r.mcc.values; J = len(d)
        hw = stats.t.ppf(0.975, J - 1) * np.sqrt((1 / J + n_te / n_tr) * d.var(ddof=1))
        tests.append(dict(model=m, diff=diff, ci=[diff - hw, diff + hw], t=t, p=p, wilcoxon_p=w))
    T = pd.DataFrame(tests)
    if len(T):
        T['p_holm'] = holm(T.p.values)
    return S, T


if __name__ == '__main__':
    res = {}
    for ds, prot in [('iot', 'device'), ('iot', 'time'), ('iot', 'random'), ('malmem', 'family'), ('malmem', 'random')]:
        D = per_run(ds, prot)
        if D is None:
            continue
        D.to_csv(os.path.join(OUT, f'runs_{ds}_{prot}.csv'), index=False)
        main_models = [m for m in ['lr', 'rf', 'xgb', 'lgbm', 'mlp', 'lstm', 'transformer', 'vmmud_v1', 'vmmud'] if m in set(D.model)]
        S, T = summarize(D, 'vmmud', main_models)
        res[f'{ds}_{prot}'] = dict(summary=S.to_dict('records'), tests=T.to_dict('records'))
        print('=====', ds, prot, 'runs per model', D.groupby('model').size().to_dict())
        cols = [c for c in ['name', 'mcc', 'mcc_sd', 'pr_auc', 'roc_auc', 'f1', 'fpr', 'ece', 'pooled_mcc'] if c in S]
        print(S[cols].round(3).to_string(index=False))
        if len(T):
            print(T.round(4).to_string(index=False))
        if ds == 'iot' and prot == 'device':
            abl = ['vmmud', 'abl_noattn', 'abl_nocnn', 'abl_nolstm', 'abl_T1']
            S2, T2 = summarize(D, 'vmmud', abl)
            res['ablation'] = dict(summary=S2.to_dict('records'), tests=T2.to_dict('records'))
            print(S2[['name', 'mcc', 'mcc_sd', 'pr_auc', 'ece', 'pooled_mcc']].round(3).to_string(index=False)); print(T2.round(4).to_string(index=False))
    json.dump(res, open(os.path.join(OUT, 'main_summary.json'), 'w'), indent=1, default=float)
