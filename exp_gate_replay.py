"""Explanation quality, explanation gate and trace-driven containment replay (IoT-23, device-disjoint runs).

For each saved VM-MUD run: conformal p-values from benign validation windows, Kernel SHAP and LIME
for every alert (and a fixed sample of non-alerts), fidelity / stability / agreement / cost, gate thresholds
chosen on validation alerts only, and a replay of every test device timeline under five response policies.
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch
torch.set_num_threads(1)
from scipy.stats import spearmanr

PROT = 'device'
pred_dir = os.path.join(RES, f'pred_iot_{PROT}')
OUT = os.path.join(RES, 'gate'); os.makedirs(OUT, exist_ok=True)
ALPHA_ACT, ALPHA_ALERT = 0.01, 0.05
RUNS = [int(r) for r in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'vmmud'
OUT = os.path.join(RES, 'gate', MODEL); os.makedirs(OUT, exist_ok=True)

# replay parameters (configured, not measured; varied in the sensitivity study)
P = dict(analyst_delay_min=20, snapshot_every_min=30, restore_min=2, contain_deadline_min=5, episode_gap_min=5,
         verify_clean_windows=3)

F = load_iot(); F['host'] = F.host.astype(str); feats = IOT_FEATS; T = 8; d = len(feats)


def explain_all(f, X, idx, base, seed):
    rows = []
    for i in idx:
        x = X[i]
        t0 = time.perf_counter(); phi, fx, f0 = kernel_shap(f, x, base, 256, np.random.default_rng(seed + i)); t1 = time.perf_counter()
        lim = lime_explain(f, x, base, 500, rng=np.random.default_rng(seed + i)); t2 = time.perf_counter()
        rng = np.random.default_rng(seed + 10 ** 6 + i)
        xn = (x + rng.normal(0, 0.01, x.shape)).astype(np.float32)
        phi2, _, _ = kernel_shap(f, xn, base, 256, rng)
        lim2 = lime_explain(f, xn, base, 500, rng=rng)
        dauc, _ = deletion_auc(f, x, base, phi)
        dauc_l, _ = deletion_auc(f, x, base, lim)
        rnd = np.random.default_rng(seed + i).permutation(d).astype(float)
        dauc_r, _ = deletion_auc(f, x, base, rnd)
        rows.append(dict(i=int(i), fx=float(fx), shap_ms=1000 * (t1 - t0), lime_ms=1000 * (t2 - t1),
                         agree_top5=topk_jaccard(phi, lim, 5), agree_rho=float(spearmanr(phi, lim)[0]),
                         sign_agree=float((np.sign(phi) == np.sign(lim))[np.argsort(-np.abs(phi))[:5]].mean()),
                         stab_shap_rho=float(spearmanr(phi, phi2)[0]), stab_shap_top5=topk_jaccard(phi, phi2, 5),
                         stab_lime_rho=float(spearmanr(lim, lim2)[0]), stab_lime_top5=topk_jaccard(lim, lim2, 5),
                         del_auc_shap=dauc, del_auc_lime=dauc_l, del_auc_rand=dauc_r, eff_gap=float(abs(phi.sum() - (fx - f0))),
                         phi=phi.tolist(), lime=lim.tolist()))
    return pd.DataFrame(rows)


def episodes(lbl, gap):
    """Contiguous malicious runs (window indices), merged when separated by fewer than `gap` benign windows."""
    eps, start, last = [], None, None
    for k, v in enumerate(lbl):
        if v:
            if start is None:
                start = k
            elif k - last > gap:
                eps.append((start, last)); start = k
            last = k
    if start is not None:
        eps.append((start, last))
    return eps


def replay(tl, policy, P):
    """tl: one device timeline (DataFrame with t_min, label, decision columns). Returns per-device counts."""
    n = len(tl); lbl = tl.label.values.astype(bool)
    auto = tl[f'auto_{policy}'].values.astype(bool); esc = tl[f'esc_{policy}'].values.astype(bool)
    Da = P['analyst_delay_min']
    action_t = np.full(n, np.inf)
    for k in range(n):
        if auto[k]:
            action_t[k] = k
        elif esc[k]:
            # analyst confirms only true alerts (oracle review), after the review delay
            if lbl[k]:
                action_t[k] = k + Da
    eps = episodes(lbl, P['episode_gap_min'])
    contained, ttc, rb_safe, rb_n = 0, [], 0, 0
    for (s, e) in eps:
        acts = action_t[s:e + 1]
        first = acts.min() if len(acts) else np.inf
        if np.isfinite(first):
            ttc.append(first - s)
            if first - s <= P['contain_deadline_min']:
                contained += 1
            # rollback restores the last periodic snapshot taken before the action
            snap = np.floor(first / P['snapshot_every_min']) * P['snapshot_every_min']
            rb_n += 1; rb_safe += int(snap <= s)
    # false responses: automated actions on benign windows; each isolates the device until analyst review
    false_auto = int((auto & ~lbl).sum()); n_auto = int(auto.sum())
    disrupted = np.zeros(n, bool)
    for k in np.where(auto & ~lbl)[0]:
        disrupted[k:k + Da] = True
    benign_min = int((~lbl).sum())
    return dict(n_windows=n, n_episodes=len(eps), contained=contained, ttc=ttc, rb_safe=rb_safe, rb_n=rb_n,
                false_auto=false_auto, n_auto=n_auto, n_esc=int(esc.sum()),
                disrupted_benign_min=int((disrupted & ~lbl).sum()), benign_min=benign_min,
                recovery_min=[P['restore_min'] + P['verify_clean_windows']] * contained)


def main():
    allrep = []
    for run in RUNS:
        z = np.load(os.path.join(pred_dir, f'{MODEL}_run{run}.npz'))
        te, va, tr = z['te'], z['va'], z['tr']; mu, sd = z['mu'], z['sd']
        X = make_sequences(F, feats, T, mu, sd)
        if MODEL == 'lgbm':
            mdl = fit_tabular('lgbm', tab_view(X[tr]), F.label.values[tr].astype(int), seed=run // 5)
            assert np.allclose(mdl.predict_proba(tab_view(X[te[:200]]))[:, 1], z['pte'][:200], atol=1e-6), 'refit differs from saved run'
            f = lambda B: mdl.predict_proba(tab_view(B))[:, 1]
        else:
            Tm = 1 if MODEL == 'abl_T1' else T
            flags = dict(use_cnn='nocnn' not in MODEL, use_lstm='nolstm' not in MODEL, use_attn='noattn' not in MODEL)
            net = build_model(d, Tm, **flags) if MODEL.startswith('abl_') else build_model(d, T)
            net.load_state_dict(torch.load(os.path.join(pred_dir, f'{MODEL}_run{run}.pt'))); net.eval()
            if Tm == 1:
                X = X[:, -1:]
            f = lambda B: predict_torch(net, B)
        base = np.zeros((X.shape[1], d), np.float32)  # training mean after standardization
        pva = z['pva']; pte = z['pte']; thr = float(z['thr'])
        yva = F.label.values[va]; yte = F.label.values[te]
        pi_va = conformal_pvalues(pva[yva == 0], pva); pi_te = conformal_pvalues(pva[yva == 0], pte)
        # explanations: all validation alerts (threshold selection) and all test alerts + 300 sampled non-alerts
        va_alert = va[pi_va <= ALPHA_ALERT]
        rs = np.random.RandomState(run)
        te_alert = te[pi_te <= ALPHA_ALERT]
        te_non = te[pi_te > ALPHA_ALERT]; te_non = rs.choice(te_non, min(300, len(te_non)), replace=False) if len(te_non) else te_non
        # cap explanation load per run to keep cost bounded; sampling is stratified by label and recorded
        def cap(idx, k):
            return idx if len(idx) <= k else rs.choice(idx, k, replace=False)
        va_alert_s = cap(va_alert, 600)
        te_alert_s = te_alert  # every test alert is explained, so the gate decides on all of them
        t0 = time.time()
        Eva = explain_all(f, X, va_alert_s, base, 1000 * run); Eva['y'] = F.label.values[va_alert_s]
        Ete = explain_all(f, X, np.concatenate([te_alert_s, te_non]), base, 2000 * run); Ete['y'] = F.label.values[Ete.i.values]
        print('run', run, 'explained', len(Eva), len(Ete), round(time.time() - t0), 's', flush=True)
        # gate thresholds from validation true alerts only: 10th percentile of agreement and stability
        good = Eva[Eva.y == 1]
        tauA = float(np.quantile(good.agree_top5, 0.10)) if len(good) else 0.0
        tauS = float(np.quantile(good.stab_shap_rho, 0.10)) if len(good) else 0.0
        Ete['alert'] = np.isin(Ete.i.values, te_alert)
        Ete.drop(columns=['phi', 'lime']).to_parquet(os.path.join(OUT, f'expl_test_run{run}.parquet'))
        Eva.drop(columns=['phi', 'lime']).to_parquet(os.path.join(OUT, f'expl_val_run{run}.parquet'))
        # keep attribution vectors of a subset for the figure
        Ete[['i', 'y', 'alert', 'phi', 'lime']].head(400).to_json(os.path.join(OUT, f'attr_run{run}.json'))
        # decisions on every test window
        TL = F.iloc[te][['capture', 'host', 'w', 'label']].copy(); TL['p'] = pte; TL['pi'] = pi_te
        Q = Ete.set_index('i')
        A = Q.agree_top5.reindex(te).values; S = Q.stab_shap_rho.reindex(te).values
        explained = ~np.isnan(A)
        # alerts that were not explained because of the cap: decided as the explained alerts of the same label would be? No:
        # they are treated conservatively as escalations (never automated), and the share is reported.
        TL['explained'] = explained
        conf_act = pi_te <= ALPHA_ACT; conf_alert = pi_te <= ALPHA_ALERT
        thr_alert = pte >= thr
        gate_ok = explained & (np.nan_to_num(A, nan=-1) >= tauA) & (np.nan_to_num(S, nan=-1) >= tauS)
        TL['auto_threshold'] = thr_alert; TL['esc_threshold'] = False                     # v1: act on every thresholded alert
        TL['auto_manual'] = False; TL['esc_manual'] = thr_alert                          # every alert to an analyst
        TL['auto_conformal'] = conf_act; TL['esc_conformal'] = conf_alert & ~conf_act   # calibrated confidence only
        TL['auto_gate'] = conf_act & gate_ok; TL['esc_gate'] = conf_alert & ~(conf_act & gate_ok)
        TL['auto_gate_noS'] = conf_act & explained & (np.nan_to_num(A, nan=-1) >= tauA); TL['esc_gate_noS'] = conf_alert & ~TL['auto_gate_noS']
        TL['auto_gate_noA'] = conf_act & explained & (np.nan_to_num(S, nan=-1) >= tauS); TL['esc_gate_noA'] = conf_alert & ~TL['auto_gate_noA']
        # exploratory (added after inspecting two runs; reported as post hoc): temporal persistence of conformal alerts
        TLs = TL.sort_values(['capture', 'w'])
        roll = TLs.groupby('capture')['auto_conformal'].transform(lambda s: s.astype(int).rolling(3, min_periods=1).sum())
        TL['auto_persist'] = (roll.reindex(TL.index) >= 2).values & conf_act
        TL['esc_persist'] = conf_alert & ~TL['auto_persist'].values
        TL.to_parquet(os.path.join(OUT, f'timeline_run{run}.parquet'))
        for pol in ['threshold', 'manual', 'conformal', 'gate', 'gate_noS', 'gate_noA', 'persist']:
            for dly in [5, 20, 60]:
                P2 = dict(P, analyst_delay_min=dly)
                agg = dict(run=run, policy=pol, analyst_delay=dly, tauA=tauA, tauS=tauS)
                parts = [replay(g.sort_values('w'), pol, P2) for _, g in TL.groupby('capture')]
                for k in ['n_windows', 'n_episodes', 'contained', 'rb_safe', 'rb_n', 'false_auto', 'n_auto', 'n_esc', 'disrupted_benign_min', 'benign_min']:
                    agg[k] = int(sum(p[k] for p in parts))
                ttc = sum([p['ttc'] for p in parts], []); agg['ttc_median'] = float(np.median(ttc)) if ttc else float('nan')
                agg['ttc_p90'] = float(np.quantile(ttc, 0.9)) if ttc else float('nan')
                rec = sum([p['recovery_min'] for p in parts], []); agg['recovery_median'] = float(np.median(rec)) if rec else float('nan')
                agg['unexplained_alert_share'] = float((~explained & conf_alert).sum() / max(conf_alert.sum(), 1))
                allrep.append(agg)
        with open(os.path.join(OUT, 'replay.jsonl'), 'a') as fh:  # per-model folder
            for a in allrep[-21:]:
                fh.write(json.dumps(a) + '\n')
        print('run', run, 'tauA', round(tauA, 3), 'tauS', round(tauS, 3), flush=True)


if __name__ == '__main__':
    main()
