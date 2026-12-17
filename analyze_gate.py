"""Explanation audit and containment replay summaries for VM-MUD and LightGBM."""
import os, json, glob, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import RES
OUT = os.path.join(RES, 'analysis'); os.makedirs(OUT, exist_ok=True)
res = {}
for model in ['vmmud', 'lgbm']:
    W = os.path.join(RES, 'gate', model)
    if not os.path.exists(os.path.join(W, 'replay.jsonl')):
        continue
    R = pd.DataFrame([json.loads(l) for l in open(os.path.join(W, 'replay.jsonl'))])
    tab = {}
    for dly in sorted(R.analyst_delay.unique()):
        S = R[R.analyst_delay == dly].groupby('policy')[['n_auto', 'false_auto', 'n_esc', 'contained', 'n_episodes', 'disrupted_benign_min',
                                                          'benign_min', 'rb_safe', 'rb_n']].sum()
        S['frr'] = S.false_auto / S.n_auto.replace(0, np.nan); S['cs'] = S.contained / S.n_episodes
        S['sd'] = S.disrupted_benign_min / S.benign_min; S['rbs'] = S.rb_safe / S.rb_n.replace(0, np.nan)
        S['auto_share'] = S.n_auto / (S.n_auto + S.n_esc)
        ttc = R[R.analyst_delay == dly].groupby('policy').ttc_median.median()
        S['ttc_median'] = ttc
        tab[int(dly)] = S.reset_index().to_dict('records')
        print(model, 'delay', dly); print(S[['n_auto', 'false_auto', 'n_esc', 'frr', 'cs', 'sd', 'rbs', 'ttc_median', 'auto_share']].round(4).to_string())
    per_run = R[R.analyst_delay == 20].pivot_table(index='run', columns='policy', values='false_auto')
    E = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(W, 'expl_test_run*.parquet'))])
    A = E[E.alert]
    sep = {c: float(roc_auc_score(1 - A.y, -A[c].fillna(-1))) for c in ['agree_top5', 'agree_rho', 'stab_shap_rho', 'stab_lime_rho']}
    # sep: probability that a random false alert has LOWER value than a random true alert
    med = A.groupby('y')[['agree_top5', 'agree_rho', 'stab_shap_rho', 'stab_lime_rho', 'del_auc_shap', 'del_auc_lime', 'del_auc_rand']].median()
    q = A.groupby('y')[['agree_top5', 'stab_shap_rho']].quantile([0.25, 0.75]).unstack()
    fid = dict(del_shap=float(E.del_auc_shap.median()), del_lime=float(E.del_auc_lime.median()), del_rand=float(E.del_auc_rand.median()),
               shap_beats_rand=float((E.del_auc_shap < E.del_auc_rand).mean()), lime_beats_rand=float((E.del_auc_lime < E.del_auc_rand).mean()),
               shap_ms=float(E.shap_ms.median()), lime_ms=float(E.lime_ms.median()), eff_gap=float(E.eff_gap.median()),
               n_alerts=int(len(A)), n_true=int(A.y.sum()), n_false=int((A.y == 0).sum()))
    tau = R[R.analyst_delay == 20].groupby('run')[['tauA', 'tauS']].first()
    res[model] = dict(replay=tab, per_run_false_auto=per_run.to_dict(), separation=sep, medians=med.to_dict(), quartiles={str(k): v for k, v in q.to_dict().items()},
                      fidelity=fid, tau=tau.to_dict())
    print(model, 'separation', {k: round(v, 3) for k, v in sep.items()}); print(med.round(3).T); print(fid); print(tau)
json.dump(res, open(os.path.join(OUT, 'gate_summary.json'), 'w'), indent=1, default=float)
