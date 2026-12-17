"""Collects every number quoted in the manuscript from the result files and fills the text templates.

Reads analysis/main_summary.json, analysis/gate_summary.json, privacy/*.jsonl, he/he.json, fl/fedavg.jsonl,
beth/beth.jsonl, eff/eff.json and gate/*/expl_*.parquet; writes values.json (every number quoted in the manuscript)."""
import os, sys, json, glob, re
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import RES
B = os.environ.get('VALUES_DIR', '.')
S = json.load(open(os.path.join(RES, 'analysis', 'main_summary.json')))
G = json.load(open(os.path.join(RES, 'analysis', 'gate_summary.json')))
V = {}
f3 = lambda x: ('%.3f' % x).replace('-', '−')
f2 = lambda x: ('%.2f' % x).replace('-', '−')
pm = lambda m, s: '%s ± %s' % (f3(m), f3(s))
NAME = {'lr': 'Logistic regression', 'rf': 'Random forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'lstm': 'LSTM',
        'transformer': 'Transformer', 'vmmud_v1': 'VM-MUD v1 (original)', 'vmmud': 'VM-MUD (revised)',
        'abl_noattn': 'Without attention', 'abl_nocnn': 'Without convolution', 'abl_nolstm': 'Without BiLSTM', 'abl_T1': 'Without context ($T=1$)'}
ORDER = ['lr', 'rf', 'xgb', 'lgbm', 'mlp', 'lstm', 'transformer', 'vmmud_v1', 'vmmud']


def summ(key):
    return {r['model']: r for r in S[key]['summary']} if key in S else {}


def tests(key):
    return {r['model']: r for r in S[key]['tests']} if key in S else {}


iot, mm = summ('iot_device'), summ('malmem_family')
# ---------------- Table: main
rows = []
for m in ORDER:
    r = iot[m]; q = mm.get(m)
    rows.append(' | '.join([NAME[m], pm(r['mcc'], r['mcc_sd']), '[%s, %s]' % (f3(r['mcc_ci'][0]), f3(r['mcc_ci'][1])), f3(r['pr_auc']),
                            f3(r['roc_auc']), f3(r['f1']), f3(r['fpr']), f3(r['ece']), pm(r['pooled_mcc'], r['pooled_mcc_sd']),
                            pm(q['mcc'], q['mcc_sd']) if q else '—']))
    V['iot_%s_mcc' % m] = f3(r['mcc'])
V['main_rows'] = '\n'.join(rows)
sds = [iot[m]['mcc_sd'] for m in ORDER]; V['iot_sd_min'] = f2(min(sds)); V['iot_sd_max'] = f2(max(sds))
T = tests('iot_device')
trow = []
for m in ORDER[:-1]:
    t = T[m]
    trow.append(' | '.join([NAME[m], f3(t['diff']), '[%s, %s]' % (f3(t['ci'][0]), f3(t['ci'][1])), f2(t['t']), f3(t['p']), f3(t['p_holm']), f3(t['wilcoxon_p'])]))
V['test_rows'] = '\n'.join(trow)
best = max(ORDER[:-1], key=lambda m: T[m]['diff'])
V['iot_best_name'] = NAME[best]; V['iot_best_diff'] = f3(T[best]['diff'])
V['iot_best_ci'] = '[%s, %s]' % (f3(T[best]['ci'][0]), f3(T[best]['ci'][1])); V['iot_best_pholm'] = f3(T[best]['p_holm'])
for m in ['xgb', 'lgbm', 'mlp']:
    V['iot_wil_%s' % m] = f3(T[m]['wilcoxon_p'])
mmv = [mm[m]['mcc'] for m in ORDER if m != 'vmmud_v1' and m in mm]
V['mm_min_mcc'] = f3(min(mmv)); V['mm_max_mcc'] = f3(max(mmv)); V['mm_v1_mcc'] = f3(mm['vmmud_v1']['mcc'])
V['mm_n_runs'] = str(mm['vmmud']['n_runs'])
# ---------------- leakage
LM = ['lgbm', 'rf', 'transformer', 'vmmud']
P = {k: summ(k) for k in ['iot_random', 'iot_time', 'iot_device', 'malmem_random', 'malmem_family']}
lrows = []
for m in LM:
    cells = [NAME[m]]
    for k in ['iot_random', 'iot_time', 'iot_device', 'malmem_random', 'malmem_family']:
        r = P[k].get(m); cells.append(pm(r['mcc'], r['mcc_sd']) if r else '—')
    lrows.append(' | '.join(cells))
V['leak_rows'] = '\n'.join(lrows)
for k, nm in [('iot_random', 'leak_iot_random'), ('iot_time', 'leak_iot_time'), ('iot_device', 'leak_iot_device')]:
    vals = [P[k][m]['mcc'] for m in LM if m in P[k]]
    V[nm + '_min'] = f3(min(vals)); V[nm + '_max'] = f3(max(vals))
for k in ['malmem_random', 'malmem_family']:
    vals = [P[k][m]['mcc'] for m in LM if m in P[k]]
    V['leak_mm_%s_range' % k.split('_')[1]] = '%s–%s' % (f3(min(vals)), f3(max(vals)))
# ---------------- ablation
A = summ('ablation'); AT = tests('ablation')
arows = []
for m in ['vmmud', 'abl_noattn', 'abl_nocnn', 'abl_nolstm', 'abl_T1']:
    r = A[m]
    if m == 'vmmud':
        tail = ['—', '—']
    else:
        t = AT[m]; tail = ['%s [%s, %s]' % (f3(t['diff']), f3(t['ci'][0]), f3(t['ci'][1])), f3(t['p_holm'])]
    arows.append(' | '.join(['Full encoder' if m == 'vmmud' else NAME[m], pm(r['mcc'], r['mcc_sd']), f3(r['pr_auc']), f3(r['ece']), f3(r['pooled_mcc'])] + tail))
V['abl_rows'] = '\n'.join(arows)
V['abl_full_mcc'] = f3(A['vmmud']['mcc']); V['abl_T1_mcc'] = f3(A['abl_T1']['mcc']); V['abl_nolstm_mcc'] = f3(A['abl_nolstm']['mcc'])
sel = json.load(open(os.path.join(RES, 'encoder_selection.json')))
V['sel_raw'] = json.dumps(sel)
# ---------------- privacy
D = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'privacy', 'dpsgd.jsonl'))])
L = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'privacy', 'local.jsonl'))])
drows = []
g = D[D.mech == 'nonprivate']
drows.append(' | '.join(['Non-private training', '0', '∞', pm(g.mixed_mcc.mean(), g.mixed_mcc.std()), f3(g.mixed_pr_auc.mean()), f3(g.mia_auc.mean()), f3(g.mia_adv.mean())]))
for e in sorted(D.eps_target.dropna().unique()):
    g = D[D.eps_target == e]
    drows.append(' | '.join(['DP-SGD, target $\\varepsilon=%g$' % e, f2(g.sigma.mean()), f2(g.eps_spent.mean()), pm(g.mixed_mcc.mean(), g.mixed_mcc.std()),
                             f3(g.mixed_pr_auc.mean()), f3(g.mia_auc.mean()), f3(g.mia_adv.mean())]))
for e in sorted(L.eps_window.unique()):
    g = L[L.eps_window == e]
    drows.append(' | '.join(['Local Laplace, $\\varepsilon_{w}=%g$' % e, '—', '%g per window' % e, pm(g.mixed_mcc.mean(), g.mixed_mcc.std()), f3(g.mixed_pr_auc.mean()), '—', '—']))
V['dp_rows'] = '\n'.join(drows)
V['_dp'] = None
npv = D[D.mech == 'nonprivate']
V['mia_np'] = 'attack AUC %s' % f3(npv.mia_auc.mean())
# ---------------- HE
H = json.load(open(os.path.join(RES, 'he', 'he.json')))
hrows = []
for r in H:
    if 'enc_ms' not in r:
        continue
    lay = r['layout'].replace('slot-packed B=', 'packed, $B=') + ('$' if 'packed' in r['layout'] else '')
    fa = lambda x: ('%.4f' % x) if x < 0.01 else ('%.3f' % x)
    ex = int(np.floor(np.log10(r['max_abs_err']))); mant = r['max_abs_err'] / 10 ** ex
    hrows.append(' | '.join(['$N=%d$, $q=\\{%s\\}$' % (r['N'], ','.join(str(c) for c in r['coeff'])), lay, fa(r['enc_ms']), fa(r['eval_ms']), fa(r['dec_ms']),
                             '%.1f kB' % (r['ct_bytes_per_window'] / 1000), '$%.1f\\times10^{%d}$' % (mant, ex)]))
deg2 = [r for r in H if '2-layer' in r['layout']][0]
hrows.append(' | '.join(['$N=16384$', 'per window, degree-2 head', '—', f3(deg2['eval_ms']), '—', '—', '—']))
V['he_rows'] = '\n'.join(hrows)
pw = [r for r in H if r['layout'] == 'per-window' and r['N'] == 8192][0]; pk = [r for r in H if r['layout'].startswith('slot') and r['N'] == 8192][0]
V['he_eval_pw'] = '%.1f' % (pw['enc_ms'] + pw['eval_ms'] + pw['dec_ms']); V['he_ct_pw'] = '%.0f' % (pw['ct_bytes_per_window'] / 1000)
V['he_eval_pk'] = '%.3f' % (pk['enc_ms'] + pk['eval_ms'] + pk['dec_ms']); V['he_ct_pk'] = '%.1f' % (pk['ct_bytes_per_window'] / 1000)
V['he_slots'] = '{:,}'.format(pk['n_windows']); V['he_err'] = '%.1e' % pk['max_abs_err']; V['he_deg2'] = '%.0f' % deg2['eval_ms']
V['he_keygen'] = '%.2f' % pw['keygen_s']; V['he_ctx_mb'] = '%.1f' % (pw['pubctx_bytes'] / 1e6)
# ---------------- FL
FL = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'fl', 'fedavg.jsonl'))])
frows = []
UP = {}
for l in open(os.path.join(RES, 'logs', 'fl.log')):
    if l.startswith('{') and 'central_upload_bytes' in l:
        q = json.loads(l); UP[q['run']] = q['central_upload_bytes']
for run, g in FL.groupby('run'):
    g = g.sort_values('round'); last = g.iloc[-1]; bi = g.mcc.idxmax()
    frows.append(' | '.join([str(run + 1), '%s / %s' % (f3(last.central_mcc), f3(last.central_mixed_mcc)), '%s / %s' % (f3(last.mcc), f3(last.mixed_mcc)),
                             '%s (round %d)' % (f3(g.loc[bi, 'mcc']), g.loc[bi, 'round']), '%.1f MB' % (last.bytes / 1e6), '%.2f MB' % (UP[run] / 1e6)]))
V['fl_rows'] = '\n'.join(frows)
V['_fl'] = FL.groupby('run').agg(params=('params', 'first'), clients=('clients', 'first'), bytes=('bytes', 'max'), reached=('reached95', 'max'), wall=('wall_s', 'max')).to_dict('index')
# ---------------- explanations
xr = []
for mdl, nm in [('vmmud', 'VM-MUD'), ('lgbm', 'LightGBM')]:
    q = G[mdl]; md = q['medians']; sp = q['separation']
    _E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RES, 'gate', mdl, 'expl_test_run*.parquet')))]); _A = _E[_E.alert]
    fd = dict(del_shap=_A.del_auc_shap.median(), del_lime=_A.del_auc_lime.median(), del_rand=_A.del_auc_rand.median(),
              shap_beats_rand=(_A.del_auc_shap < _A.del_auc_rand).mean(), shap_ms=_A.shap_ms.median(), lime_ms=_A.lime_ms.median(),
              n_alerts=len(_A), n_false=int((_A.y == 0).sum()))
    xr.append(' | '.join([nm, '%s / %s / %s' % (f3(fd['del_shap']), f3(fd['del_lime']), f3(fd['del_rand'])), '%.1f%%' % (100 * fd['shap_beats_rand']),
                          f2(md['agree_top5']['1']), f2(md['agree_top5']['0']), f2(md['stab_shap_rho']['1']), f2(md['stab_shap_rho']['0']),
                          f2(sp['agree_top5']), f2(sp['stab_shap_rho']), '%.1f / %.1f' % (fd['shap_ms'], fd['lime_ms'])]))
    k = 'vm' if mdl == 'vmmud' else 'lg'
    V['del_shap_' + k] = f3(fd['del_shap']); V['del_rand_' + k] = f3(fd['del_rand']); V['shap_beats_' + k] = '%.1f%%' % (100 * fd['shap_beats_rand'])
    V['agree_false_' + k] = f2(md['agree_top5']['0']); V['agree_true_' + k] = f2(md['agree_top5']['1'])
    V['stab_false_' + k] = f2(md['stab_shap_rho']['0']); V['stab_true_' + k] = f2(md['stab_shap_rho']['1'])
    V['sep_agree_' + k] = f2(sp['agree_top5']); V['sep_stab_' + k] = f2(sp['stab_shap_rho'])
    V['n_alerts_' + ('vmmud' if k == 'vm' else 'lgbm')] = '{:,} ({:,} false)'.format(fd['n_alerts'], fd['n_false'])
    V['shap_ms_' + k] = '%.1f' % fd['shap_ms']; V['lime_ms_' + k] = '%.1f' % fd['lime_ms']
V['xai_rows'] = '\n'.join(xr)
# ---------------- replay
POL = [('threshold', 'Threshold (original)'), ('conformal', 'Conformal, act on all'), ('gate', 'Explanation gate'), ('gate_noA', 'Gate without agreement'),
       ('gate_noS', 'Gate without stability'), ('persist', 'Persistence (post hoc)'), ('manual', 'Analyst only')]
rr = []
for mdl, nm in [('vmmud', 'VM-MUD'), ('lgbm', 'LightGBM')]:
    R = {r['policy']: r for r in G[mdl]['replay']['20']}
    for p, pn in POL:
        r = R[p]
        rr.append(' | '.join([nm, pn, '{:,}'.format(r['n_auto']), f3(r['frr']) if r['n_auto'] else '—', '{:,}'.format(r['n_esc']), f3(r['cs']), f3(r['sd']),
                              f3(r['rbs']) if r['rb_n'] else '—', '%g' % r['ttc_median'] if r['ttc_median'] == r['ttc_median'] else '—']))
    k = 'vm' if mdl == 'vmmud' else 'lg'
    for p in ['threshold', 'conformal', 'gate', 'gate_noA', 'gate_noS', 'persist']:
        pk_ = {'gate_noA': 'noA', 'gate_noS': 'noS', 'threshold': 'thr', 'conformal': 'conf', 'persist': 'pers'}.get(p, p)
        V['%s_%s_frr' % (k, pk_)] = f3(R[p]['frr']); V['%s_%s_cs' % (k, pk_)] = f3(R[p]['cs']); V['%s_%s_sd' % (k, pk_)] = f3(R[p]['sd'])
        V['%s_%s_rbs' % (k, pk_)] = f3(R[p]['rbs']); V['%s_%s_esc' % (k, pk_)] = '{:,}'.format(R[p]['n_esc'])
    for dl in ['5', '60']:
        R2 = {r['policy']: r for r in G[mdl]['replay'][dl]}
        V['%s_gate_cs%s' % (k, dl)] = f3(R2['gate']['cs']); V['%s_gate_sd%s' % (k, dl)] = f3(R2['gate']['sd'])
        V['%s_conf_cs%s' % (k, dl)] = f3(R2['conformal']['cs']); V['%s_conf_sd%s' % (k, dl)] = f3(R2['conformal']['sd'])
    V['%s_false_per_run' % k] = json.dumps(G[mdl]['per_run_false_auto'])
V['replay_rows'] = '\n'.join(rr)

# ---------------- extra values (selection, validation alerts, post hoc deletion, BETH, efficiency, prose snippets)
from sklearn.metrics import roc_auc_score
V['abl_nocnn_mcc'] = f3(A['abl_nocnn']['mcc']); V['abl_noattn_mcc'] = f3(A['abl_noattn']['mcc'])
tb = sel['table']; V['sel_full'] = f3(tb['vmmud']); V['sel_range'] = '%s–%s' % (f3(min(v for k, v in tb.items() if k != 'vmmud')), f3(max(v for k, v in tb.items() if k != 'vmmud')))
for mdl, k in [('vmmud', 'vm'), ('lgbm', 'lg')]:
    Ev = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RES, 'gate', mdl, 'expl_val_run*.parquet')))]); Av = Ev  # every validation row is an alert
    V['val_false_' + k] = str(int((Av.y == 0).sum())); V['val_alerts_' + k] = '{:,}'.format(len(Av))
    V['val_sep_' + k] = f2(roc_auc_score(1 - Av.y, -Av.agree_top5.fillna(-1)))
    V['val_sep_stab_' + k] = f2(roc_auc_score(1 - Av.y, -Av.stab_shap_rho.fillna(-1)))
    Et = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RES, 'gate', mdl, 'expl_test_run*.parquet')))]); At = Et[Et.alert]
    V['posthoc_del_' + k] = f2(roc_auc_score(1 - At.y, At.del_auc_shap))
    V['del_false_' + k] = f2(At.loc[At.y == 0, 'del_auc_shap'].median()); V['del_true_' + k] = f2(At.loc[At.y == 1, 'del_auc_shap'].median())
pr = G['vmmud']['per_run_false_auto']
V['vm_conf_false_runs'] = ', '.join('%d' % pr['conformal'][str(i)] for i in range(5))
V['vm_gate_false_runs'] = ', '.join('%d' % pr['gate'][str(i)] for i in range(5))
# BETH
Bt = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'beth', 'beth.jsonl'))])
BN = {'iforest': 'Isolation forest', 'ocsvm': 'One-class SVM', 'autoencoder': 'Autoencoder', 'vmmud_forecast': 'VM-MUD forecaster'}
br = []
for m in ['iforest', 'ocsvm', 'autoencoder', 'vmmud_forecast']:
    g = Bt[Bt.model == m]
    br.append(' | '.join([BN[m], pm(g.roc_auc.mean(), g.roc_auc.std()), pm(g.pr_auc.mean(), g.pr_auc.std()), pm(g.tpr_alpha.mean(), g.tpr_alpha.std()),
                          pm(g.fpr_heldout_benign_hosts.mean(), g.fpr_heldout_benign_hosts.std()), pm(g.fpr_attacked_host_benign.mean(), g.fpr_attacked_host_benign.std())]))
V['beth_rows'] = '\n'.join(br)
bg = Bt.groupby('model').mean(numeric_only=True)
V['_beth'] = bg.round(4).to_dict()
# efficiency
EF = json.load(open(os.path.join(RES, 'eff', 'eff.json')))
V['_eff'] = EF

# ---------------- Format 3 condensed tables
V['main3_rows'] = '\n'.join(' | '.join([NAME[m], pm(iot[m]['mcc'], iot[m]['mcc_sd']), f3(iot[m]['pr_auc']), pm(mm[m]['mcc'], mm[m]['mcc_sd'])]) for m in ORDER)
d3 = []
g = D[D.mech == 'nonprivate']; d3.append(' | '.join(['Non-private', '∞', pm(g.mixed_mcc.mean(), g.mixed_mcc.std()), f3(g.mia_auc.mean())]))
for e in [0.5, 1.0, 8.0]:
    g = D[D.eps_target == e]; d3.append(' | '.join(['DP-SGD, $\\varepsilon=%g$' % e, f2(g.eps_spent.mean()), pm(g.mixed_mcc.mean(), g.mixed_mcc.std()), f3(g.mia_auc.mean())]))
for e in [4.0, 73.6]:
    g = L[L.eps_window == e]; d3.append(' | '.join(['Local Laplace', '$\\varepsilon_{w}=%g$' % e, pm(g.mixed_mcc.mean(), g.mixed_mcc.std()), '—']))
V['dp3_rows'] = '\n'.join(d3)
r3 = []
for mdl, nm in [('vmmud', 'VM-MUD'), ('lgbm', 'LightGBM')]:
    R = {r['policy']: r for r in G[mdl]['replay']['20']}
    for p, pn in [('threshold', 'Threshold'), ('conformal', 'Conformal'), ('gate', 'Gate'), ('gate_noA', 'Gate, no agreement'), ('gate_noS', 'Gate, no stability')]:
        r = R[p]; r3.append(' | '.join([nm, pn, f3(r['frr']), f3(r['cs']), f3(r['sd']), f3(r['rbs'])]))
V['replay3_rows'] = '\n'.join(r3)
V['abl_maxdiff'] = f3(max(abs(AT[m]['diff']) for m in AT))

b3 = []
for m in ['iforest', 'ocsvm', 'autoencoder', 'vmmud_forecast']:
    g = Bt[Bt.model == m]; b3.append(' | '.join([BN[m], f3(g.roc_auc.mean()), f3(g.tpr_alpha.mean()), f3(g.fpr_heldout_benign_hosts.mean())]))
V['beth3_rows'] = '\n'.join(b3)
V['eff3_rows'] = '\n'.join(['Feature extraction (148 flows) | %.2f ms' % EF['extract_ms_per_window'], 'Encoder, batch of 256 | %.3f ms' % EF['encoder_ms_per_window_batch256'],
                            'Packed CKKS head | %.3f ms' % EF['he_packed_ms_per_window'], 'Kernel SHAP, per alert | %.1f ms' % EF['shap_ms_median'],
                            'LIME, per alert | %.1f ms' % EF['lime_ms_median'], 'Gate, per alert | %.1f ms' % EF['alert_cost_ms']])
json.dump(V, open(os.path.join(B, 'values.json'), 'w'), indent=1, default=str)
print('keys', len(V))
