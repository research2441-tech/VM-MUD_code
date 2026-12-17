# Result figures for the revised VM-MUD manuscript. Exec after the figure-style helpers are loaded.
# Grayscale only; series told apart by marker shape, hatch and direct labels.
import os, json, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FixedLocator, NullLocator
if 'check_figure' not in globals():  # stand-alone use: plain matplotlib settings
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                         'axes.titleweight': 'normal', 'axes.titlelocation': 'left'})
    def check_figure(*a, **k):
        return None
    def panel_letter(ax, letter, dx=-0.18, dy=1.02):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')
RES = os.path.join(os.environ.get('CS_WORKDIR', '.'), '.cache', 'res')
OUTD = 'figs'; os.makedirs(OUTD, exist_ok=True)
NAMES = {'lr': 'Logistic regression', 'rf': 'Random forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'lstm': 'LSTM',
         'transformer': 'Transformer', 'vmmud_v1': 'VM-MUD v1', 'vmmud': 'VM-MUD (revised)'}
K, G1, G2, G3 = '#000000', '#4D4D4D', '#7A7A7A', '#A6A6A6'


def fig_folds():
    D = pd.read_csv(os.path.join(RES, 'analysis', 'runs_iot_device.csv'))
    order = ['vmmud', 'vmmud_v1', 'transformer', 'lstm', 'mlp', 'lgbm', 'xgb', 'rf', 'lr']
    fig, ax = plt.subplots(figsize=(2.95, 3.0))
    rs = np.random.RandomState(0)
    for i, m in enumerate(order):
        v = D[D.model == m].mcc.values
        ax.scatter(v, i + rs.uniform(-0.17, 0.17, len(v)), s=12, facecolor='white', edgecolor=K if m == 'vmmud' else G2, linewidth=0.8, zorder=3)
        med = np.median(v); ax.plot([med, med], [i - 0.32, i + 0.32], color=K, lw=1.8, zorder=4)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[m] for m in order])
    ax.set_xlabel('MCC, mixed-device test windows'); ax.axvline(0, color=G3, lw=0.6, ls=':', zorder=1)
    ax.set_xlim(-0.52, 1.1); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_title('Spread across runs', loc='left')
    p = f'{OUTD}/fig2_fold_variance.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=3.5, min_pt=7); plt.close(fig); return r


def fig_leakage():
    MOD = [('lgbm', 'o'), ('rf', 's'), ('transformer', '^'), ('vmmud', 'D')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[3, 2], wspace=0.28))
    for ax, ds, prots, labels in [(axs[0], 'iot', ['random', 'time', 'device'], ['Random\nwindows', 'Time-\nforward', 'Device-\ndisjoint']),
                                  (axs[1], 'malmem', ['random', 'family'], ['Random\nrecords', 'Family-\ndisjoint'])]:
        for j, (m, mk) in enumerate(MOD):
            xs, ys, es = [], [], []
            for i, p in enumerate(prots):
                f = os.path.join(RES, 'analysis', f'runs_{ds}_{p}.csv')
                if not os.path.exists(f):
                    continue
                D = pd.read_csv(f); v = D[D.model == m].mcc.values
                if len(v) == 0:
                    continue
                xs.append(i + (j - 1.5) * 0.12); ys.append(v.mean()); es.append(v.std(ddof=1))
            ax.errorbar(xs, ys, yerr=es, fmt=mk, ms=5, mfc='white' if m != 'vmmud' else K, mec=K, ecolor=G2, elinewidth=0.8, capsize=2,
                        color=K, lw=0.8, ls='-', label=NAMES[m])
        ax.set_xticks(range(len(prots))); ax.set_xticklabels(labels); ax.set_xlim(-0.5, len(prots) - 0.5)
        ax.axhline(0, color=G3, lw=0.6, ls=':')
    axs[0].set_ylabel('MCC (mean ± SD, 10 runs)'); axs[0].set_title('IoT-23 (mixed devices)', loc='left'); axs[1].set_title('CIC-MalMem-2022', loc='left')
    axs[0].set_ylim(-0.35, 1.08); axs[1].set_ylim(0.0, 1.08)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.08), handletextpad=0.3, columnspacing=1.2)
    panel_letter(axs[0], 'a'); panel_letter(axs[1], 'b')
    p = f'{OUTD}/fig3_leakage.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=7.2, min_pt=7); plt.close(fig); return r


def fig_privacy():
    D = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'privacy', 'dpsgd.jsonl'))])
    L = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'privacy', 'local.jsonl'))])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.42))
    dp = D[D.mech == 'dpsgd'].groupby('eps_target'); npv = D[D.mech == 'nonprivate']
    lo = L.groupby('eps_window')
    ax = axs[0]
    e = np.array(sorted(dp.groups)); m = dp.mixed_mcc.mean().loc[e].values; s = dp.mixed_mcc.std().loc[e].values
    ax.errorbar(e, m, yerr=s, fmt='o-', color=K, mfc=K, ms=4, capsize=2, lw=1.2, label='DP-SGD, $\\varepsilon$ ($\\delta=10^{-5}$)')
    e2 = np.array(sorted(lo.groups)); m2 = lo.mixed_mcc.mean().loc[e2].values; s2 = lo.mixed_mcc.std().loc[e2].values
    ax.errorbar(e2, m2, yerr=s2, fmt='s--', color=G2, mfc='white', mec=G2, ms=4, capsize=2, lw=1.0, label='Local Laplace, $\\varepsilon_{w}$ per window')
    ax.axhline(npv.mixed_mcc.mean(), color=K, ls=':', lw=1.0, label='Non-private (same training windows)')
    ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16, 64])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['0.5', '1', '2', '4', '8', '16', '64']); ax.set_xlim(0.38, 100)
    ax.set_xlabel('Privacy budget'); ax.set_ylabel('MCC, mixed devices (3 folds)'); ax.set_title('Detection quality', loc='left')
    ax.set_ylim(-0.12, 1.0)
    ax = axs[1]
    m = dp.mia_auc.mean().loc[e].values; s = dp.mia_auc.std().loc[e].values
    ax.errorbar(e, m, yerr=s, fmt='o-', color=K, mfc=K, ms=4, capsize=2, lw=1.2, label='DP-SGD')
    ax.axhline(npv.mia_auc.mean(), color=K, ls=':', lw=1.0)
    ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['0.5', '1', '2', '4', '8']); ax.set_xlim(0.38, 11)
    lo_, hi_ = min(0.47, (m - s).min() - 0.01), max(0.54, (m + s).max() + 0.01, npv.mia_auc.mean() + 0.01)
    ax.set_ylim(lo_, hi_)
    ax.set_xlabel('DP-SGD budget $\\varepsilon$'); ax.set_ylabel('Attack AUC (0.5 = chance)'); ax.set_title('Membership exposure', loc='left')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.08), handlelength=2.4)
    panel_letter(axs[0], 'a'); panel_letter(axs[1], 'b')
    p = f'{OUTD}/fig4_privacy.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=7.2, min_pt=7); plt.close(fig); return r


def load_expl(model):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RES, 'gate', model, 'expl_test_run*.parquet')))])


def fig_expl():
    E = {m: load_expl(m) for m in ['vmmud', 'lgbm']}
    E = {m: e[e.alert] for m, e in E.items()}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.36))
    cols = [('agree_top5', 'Explainer agreement'), ('stab_shap_rho', 'SHAP stability'), ('del_auc_shap', 'Deletion AUC')]
    pos = [0.8, 1.2, 2.0, 2.4]
    for ax, (c, lab) in zip(axs, cols):
        data, hatch = [], []
        for m in ['vmmud', 'lgbm']:
            for yv in [1, 0]:
                data.append(E[m].loc[E[m].y == yv, c].dropna().values)
        bp = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True, showfliers=False, medianprops=dict(color=K, lw=1.4),
                        whiskerprops=dict(color=K, lw=0.8), capprops=dict(color=K, lw=0.8))
        for i, b in enumerate(bp['boxes']):
            b.set_facecolor(G3 if i % 2 == 0 else 'white'); b.set_edgecolor(K); b.set_linewidth(0.8)
            if i >= 2:
                b.set_hatch('////')
        ax.set_xticks([1.0, 2.2]); ax.set_xticklabels(['VM-MUD', 'LightGBM']); ax.set_title(lab, loc='left'); ax.set_xlim(0.45, 2.75); ax.set_ylim(-0.14, 1.1)
    axs[0].set_ylabel('Value per alert')
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=G3, edgecolor=K), Patch(facecolor='white', edgecolor=K)], ['True alerts', 'False alerts'],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.07))
    for a, l in zip(axs, 'abc'):
        panel_letter(a, l)
    p = f'{OUTD}/fig5_explanations.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=7.2, min_pt=7); plt.close(fig); return r


def fig_replay():
    Gs = json.load(open(os.path.join(RES, 'analysis', 'gate_summary.json')))
    POL = [('threshold', 'Threshold'), ('conformal', 'Conformal'), ('gate', 'Gate'), ('persist', 'Persistence')]
    met = [('frr', 'False-response rate'), ('sd', 'Service disruption'), ('cs', 'Contained within 5 min')]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.36))
    x = np.arange(len(POL))
    for ax, (k, lab) in zip(axs, met):
        for j, (mdl, hatch, fc) in enumerate([('vmmud', None, G1), ('lgbm', '////', 'white')]):
            R = {r['policy']: r for r in Gs[mdl]['replay']['20']}
            v = [R[p][k] for p, _ in POL]
            ax.bar(x + (j - 0.5) * 0.36, v, width=0.34, color=fc, edgecolor=K, hatch=hatch, lw=0.8, label=['VM-MUD', 'LightGBM'][j])
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in POL], rotation=30, ha='right'); ax.set_title(lab, loc='left')
        ax.set_ylim(0, 1.05 if k == 'cs' else None)
    axs[0].set_ylabel('Share')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.07))
    for a, l in zip(axs, 'abc'):
        panel_letter(a, l)
    p = f'{OUTD}/fig6_replay.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=7.2, min_pt=7); plt.close(fig); return r


def fig_fl():
    R = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, 'fl', 'fedavg.jsonl'))])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    mk = ['o', 's', '^']
    for i, (run, g) in enumerate(R.groupby('run')):
        g = g.sort_values('round')
        ax.plot(g.bytes / 1e6, g.mcc, marker=mk[i], ms=3, mfc='white', color=[K, G1, G2][i], lw=0.9)
        ax.axhline(g.central_mcc.iloc[0], color=[K, G1, G2][i], ls=':', lw=0.8)
        ax.text(g.bytes.iloc[-1] / 1e6 + 3, g.mcc.iloc[-1] - (0.06 if i == 0 else 0), f'Fold {run + 1}', va='center', fontsize=8, color=[K, G1, G1][i])
    ax.set_xlabel('Cumulative FedAvg traffic (MB)'); ax.set_ylabel('MCC, all test windows'); ax.set_title('FedAvg against central training', loc='left')
    ax.set_xlim(0, 128); ax.set_ylim(0, 1.06)
    p = f'{OUTD}/fig7_fedavg.png'; fig.savefig(p); r = check_figure(fig, p, final_width_in=3.5, min_pt=7); plt.close(fig); return r


if __name__ == '__main__':
    for fn in [fig_folds, fig_leakage, fig_privacy, fig_expl, fig_replay, fig_fl]:
        fn()
