"""VM-MUD revision: shared data, model, metric, conformal and explanation utilities.

Every experiment script imports this module. Paths are taken from the
environment variable CS_WORKDIR (work folder) and default to the current
directory when it is unset.
"""
import os, time, math, json, random
import numpy as np
import pandas as pd

WORK = os.environ.get("CS_WORKDIR", ".")
FEAT = os.path.join(WORK, ".cache", "feat")
RES = os.path.join(WORK, ".cache", "res")
os.makedirs(RES, exist_ok=True)

# ----------------------------------------------------------------------------
# Feature definitions (payload-free telemetry only; no identities)
# ----------------------------------------------------------------------------
IOT_FEATS = ['n_flows_log', 'n_peers_log', 'n_ports_log', 'out_frac', 'syn_only', 'noresp', 'tcp', 'udp',
             'icmp', 'wk_port', 'peer_priv', 'dns', 'lbo_mean', 'lbo_std', 'lbi_mean', 'lbi_std', 'ldur_mean',
             'ldur_std', 'po_log', 'pi_log', 'peer_ent', 'port_ent', 'iat_log']
BETH_FEATS = ['n_events_log', 'n_proc_log', 'n_pname_log', 'n_evtype', 'n_ns', 'fail', 'p1', 'spawn_log', 'args',
              'depth', 'g_file', 'g_delete', 'g_net', 'g_proc', 'g_priv', 'g_perm', 'g_fd', 'g_sys', 'ev_ent']
IOT_FAMILY = {'CTU-IoT-Malware-Capture-1-1': 'Hide and Seek', 'CTU-IoT-Malware-Capture-3-1': 'Muhstik',
              'CTU-IoT-Malware-Capture-7-1': 'Linux.Mirai', 'CTU-IoT-Malware-Capture-8-1': 'Hakai',
              'CTU-IoT-Malware-Capture-9-1': 'Linux.Hajime', 'CTU-IoT-Malware-Capture-20-1': 'Torii',
              'CTU-IoT-Malware-Capture-21-1': 'Torii', 'CTU-IoT-Malware-Capture-34-1': 'Mirai',
              'CTU-IoT-Malware-Capture-35-1': 'Mirai', 'CTU-IoT-Malware-Capture-36-1': 'Okiru',
              'CTU-IoT-Malware-Capture-42-1': 'Trojan', 'CTU-IoT-Malware-Capture-44-1': 'Mirai',
              'CTU-IoT-Malware-Capture-48-1': 'Mirai', 'CTU-IoT-Malware-Capture-49-1': 'Mirai',
              'CTU-IoT-Malware-Capture-52-1': 'Mirai', 'CTU-IoT-Malware-Capture-60-1': 'Gagfyt',
              'CTU-Honeypot-Capture-4-1': 'benign', 'CTU-Honeypot-Capture-5-1': 'benign', 'Somfy-01': 'benign'}


def seed_all(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_iot():
    import glob
    fs = sorted(glob.glob(os.path.join(FEAT, 'iot23', '*.parquet')))
    F = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    F['n_flows_log'] = np.log1p(F.n_flows); F['n_peers_log'] = np.log1p(F.n_peers); F['n_ports_log'] = np.log1p(F.n_ports)
    F['po_log'] = np.log1p(F.po_mean.clip(lower=0)); F['pi_log'] = np.log1p(F.pi_mean.clip(lower=0))
    F['iat_log'] = np.log1p(F.iat_mean.clip(lower=0))
    F['family'] = F.capture.map(IOT_FAMILY)
    F = F.sort_values(['capture', 'w']).reset_index(drop=True)
    return F


def load_beth():
    F = pd.read_parquet(os.path.join(FEAT, 'beth_windows.parquet'))
    F['n_proc_log'] = np.log1p(F.n_proc); F['n_pname_log'] = np.log1p(F.n_pname)
    F = F.rename(columns={'hid': 'capture', 'evil': 'label'})
    F = F.sort_values(['capture', 'w']).reset_index(drop=True)
    return F


def load_malmem():
    mm = pd.read_csv(os.path.join(WORK, '.cache', 'data', 'MalMem2022.csv'))
    mm['family'] = np.where(mm.Class == 'Benign', 'Benign', mm.Category.str.split('-').str[:2].str.join('-'))
    mm['category'] = np.where(mm.Class == 'Benign', 'Benign', mm.Category.str.split('-').str[0])
    drop = ['Category', 'Class', 'family', 'category'] + (['Filename'] if 'Filename' in mm else [])
    X = mm.drop(columns=drop)
    X = X.loc[:, X.nunique() > 1]
    keep = ~X.duplicated(keep='first')
    n_dup = int((~keep).sum())
    mm = mm[keep].reset_index(drop=True); X = X[keep].reset_index(drop=True)
    feats = list(X.columns)
    out = X.copy()
    out = np.sign(out) * np.log1p(np.abs(out))
    out['label'] = (mm.Class == 'Malware').astype(int).values
    out['family'] = mm.family.values; out['category'] = mm.category.values
    return out, feats, n_dup


def make_sequences(F, feats, T, mu=None, sd=None):
    """Return X (n, T, d) of standardized, clipped features ending at each window,
    plus the row index of the target window. Windows from other captures are never mixed."""
    Z = F[feats].values.astype(np.float32)
    if mu is not None:
        Z = np.clip((Z - mu) / sd, -6, 6)
    n, d = Z.shape
    X = np.zeros((n, T, d), np.float32)
    cap = F.capture.values; w = F.w.values
    for i in range(n):
        X[i, -1] = Z[i]
        for k in range(1, T):
            j = i - k
            if j < 0 or cap[j] != cap[i] or w[i] - w[j] > T:  # stay within the capture and the time horizon
                break
            X[i, T - 1 - (w[i] - w[j])] = Z[j]
    return X


def fit_scaler(Z):
    mu = Z.mean(0); sd = Z.std(0); sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def ece_score(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(y, p, thr=0.5):
    from sklearn.metrics import (matthews_corrcoef, f1_score, precision_score, recall_score, roc_auc_score,
                                 average_precision_score, balanced_accuracy_score, brier_score_loss)
    y = np.asarray(y).astype(int); p = np.asarray(p, float); yh = (p >= thr).astype(int)
    neg = y == 0
    out = dict(mcc=matthews_corrcoef(y, yh), f1=f1_score(y, yh, zero_division=0),
               precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh, zero_division=0),
               fpr=float(yh[neg].mean()) if neg.any() else float('nan'), bacc=balanced_accuracy_score(y, yh),
               acc=float((yh == y).mean()), brier=brier_score_loss(y, p), ece=ece_score(y, p), n=int(len(y)), pos=int(y.sum()))
    if 0 < y.sum() < len(y):
        out['roc_auc'] = roc_auc_score(y, p); out['pr_auc'] = average_precision_score(y, p)
    else:
        out['roc_auc'] = float('nan'); out['pr_auc'] = float('nan')
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def best_threshold(y, p):
    from sklearn.metrics import matthews_corrcoef
    cand = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    best, bt = -2, 0.5
    for t in cand:
        m = matthews_corrcoef(y, (p >= t).astype(int))
        if m > best:
            best, bt = m, t
    return float(bt)


# ----------------------------------------------------------------------------
# Model: CNN -> BiLSTM -> additive attention -> embedding -> linear head
# ----------------------------------------------------------------------------
def build_model(d, T, use_cnn=True, use_lstm=True, use_attn=True, ch=48, hid=32, zdim=32, dp=False):
    import torch, torch.nn as nn

    class VMMUD(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_cnn, self.use_lstm, self.use_attn = use_cnn, use_lstm, use_attn
            cin = d
            if use_cnn:
                self.conv1 = nn.Conv1d(d, ch, 3, padding=1); self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
                cin = ch
            if use_lstm:
                if dp:
                    from opacus.layers import DPLSTM
                    self.rnn = DPLSTM(cin, hid, batch_first=True, bidirectional=True)
                else:
                    self.rnn = nn.LSTM(cin, hid, batch_first=True, bidirectional=True)
                hdim = 2 * hid
            else:
                self.proj = nn.Linear(cin, 2 * hid); hdim = 2 * hid
            if use_attn:
                self.att_W = nn.Linear(hdim, hdim); self.att_v = nn.Linear(hdim, 1, bias=False)
            self.skip = nn.Linear(d, hdim)
            self.norm = nn.LayerNorm(hdim)
            self.emb = nn.Linear(hdim, zdim)
            self.head = nn.Linear(zdim, 1)
            self.act = nn.GELU()

        def encode(self, x, return_alpha=False):
            h = x
            if self.use_cnn:
                h = h.transpose(1, 2)
                h = self.act(self.conv1(h)); h = self.act(self.conv2(h)) + h
                h = h.transpose(1, 2)
            if self.use_lstm:
                h, _ = self.rnn(h)
            else:
                h = self.act(self.proj(h))
            if self.use_attn:
                s = self.att_v(torch.tanh(self.att_W(h))).squeeze(-1)
                a = torch.softmax(s, dim=1)
            else:
                a = torch.full(h.shape[:2], 1.0 / h.shape[1], device=h.device)
            pooled = (a.unsqueeze(-1) * h).sum(1)
            z = self.act(self.emb(self.norm(pooled + self.skip(x[:, -1]))))
            return (z, a) if return_alpha else z

        def forward(self, x):
            return self.head(self.encode(x)).squeeze(-1)

    return VMMUD()


def build_seq_baseline(kind, d, T, hid=48):
    import torch, torch.nn as nn

    class LSTMB(nn.Module):
        def __init__(self):
            super().__init__(); self.rnn = nn.LSTM(d, hid, batch_first=True); self.out = nn.Linear(hid, 1)
        def forward(self, x):
            h, _ = self.rnn(x); return self.out(h[:, -1]).squeeze(-1)

    class TRF(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(d, 32); self.pos = nn.Parameter(torch.zeros(1, T, 32))
            layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2); self.out = nn.Linear(32, 1)
        def forward(self, x):
            h = self.enc(self.inp(x) + self.pos); return self.out(h.mean(1)).squeeze(-1)

    class MLPS(nn.Module):  # last-window MLP, same optimiser as the sequence models
        def __init__(self):
            super().__init__(); self.f = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        def forward(self, x):
            return self.f(x[:, -1]).squeeze(-1)
    return {'lstm': LSTMB, 'transformer': TRF, 'mlp': MLPS}[kind]()


def train_torch(model, Xtr, ytr, Xva, yva, seed=0, epochs=25, lr=2e-3, bs=256, patience=4, verbose=False):
    import torch, torch.nn as nn
    seed_all(seed); torch.set_num_threads(2)
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva); yva_t = torch.tensor(yva, dtype=torch.float32)
    pos = max(ytr.sum(), 1); neg = max(len(ytr) - ytr.sum(), 1)
    pw = torch.tensor(float(np.clip(neg / pos, 0.2, 5.0)))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, bstate, bad = 1e9, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); l = lossf(model(Xtr_t[idx]), ytr_t[idx]); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xva_t), yva_t))
        if vl < best - 1e-4:
            best, bad = vl, 0; bstate = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(bstate)
    model.eval()
    return model, ep + 1


def predict_torch(model, X, bs=2048):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.tensor(X[i:i + bs]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def tab_view(X):
    """Tabular view for classical baselines: last window, mean and std over the context."""
    return np.concatenate([X[:, -1], X.mean(1), X.std(1)], axis=1)


def fit_tabular(kind, Xtr, ytr, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if kind == 'lr':
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
    elif kind == 'rf':
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight='balanced_subsample', n_jobs=2, random_state=seed)
    elif kind == 'xgb':
        from xgboost import XGBClassifier
        spw = float(np.clip((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), 0.2, 5))
        m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
                          scale_pos_weight=spw, n_jobs=2, random_state=seed, verbosity=0)
    elif kind == 'lgbm':
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.9, subsample_freq=1,
                           colsample_bytree=0.9, class_weight='balanced', n_jobs=2, random_state=seed, verbose=-1)
    m.fit(Xtr, ytr)
    return m


# ----------------------------------------------------------------------------
# Split conformal (Mondrian, benign-conditional) p-values
# ----------------------------------------------------------------------------
def conformal_pvalues(p_cal_benign, p_test):
    """p-value of the hypothesis 'window is benign': share of benign calibration scores >= test score."""
    s = np.sort(np.asarray(p_cal_benign))
    n = len(s)
    ge = n - np.searchsorted(s, np.asarray(p_test), side='left')
    return (1.0 + ge) / (n + 1.0)


# ----------------------------------------------------------------------------
# Model-agnostic explanations over feature groups (one group = one feature across the window context)
# ----------------------------------------------------------------------------
def _masked_batch(x, masks, base):
    # x (T,d), masks (m,d) in {0,1}; masked-out features replaced by base (T,d) over the whole context
    m = masks[:, None, :]
    return (m * x[None] + (1 - m) * base[None]).astype(np.float32)


def kernel_shap(f, x, base, n_coal=256, rng=None):
    """Kernel SHAP estimator (Lundberg & Lee) with paired sampling and the efficiency constraint."""
    rng = rng or np.random.default_rng(0)
    d = x.shape[1]
    sizes = np.arange(1, d)
    w_size = (d - 1) / (sizes * (d - sizes)); w_size = w_size / w_size.sum()
    half = n_coal // 2
    ks = rng.choice(sizes, size=half, p=w_size)
    Z = np.zeros((half, d), np.float32)
    for i, k in enumerate(ks):
        Z[i, rng.choice(d, k, replace=False)] = 1
    Z = np.vstack([Z, 1 - Z])
    fx = f(_masked_batch(x, np.ones((1, d)), base))[0]
    f0 = f(_masked_batch(x, np.zeros((1, d)), base))[0]
    fz = f(_masked_batch(x, Z, base))
    # constrained weighted least squares: sum(phi) = fx - f0, eliminate last coefficient
    y = fz - f0 - Z[:, -1] * (fx - f0)
    A = Z[:, :-1] - Z[:, -1:]
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    phi = np.append(sol, (fx - f0) - sol.sum())
    return phi, fx, f0


def lime_explain(f, x, base, n=500, kernel_width=None, rng=None, alpha=1.0):
    """LIME (Ribeiro et al.) with binary interpretable components, exponential kernel and ridge surrogate."""
    rng = rng or np.random.default_rng(0)
    d = x.shape[1]
    Z = (rng.random((n, d)) < 0.5).astype(np.float32); Z[0] = 1
    fz = f(_masked_batch(x, Z, base))
    dist = np.sqrt(((1 - Z) ** 2).sum(1)) / np.sqrt(d)  # cosine-like distance on binary vectors
    kw = kernel_width or 0.75
    w = np.exp(-(dist ** 2) / kw ** 2)
    Zc = np.hstack([Z, np.ones((n, 1))])
    ZW = Zc * w[:, None]
    reg = alpha * np.eye(d + 1); reg[-1, -1] = 0
    coef = np.linalg.solve(ZW.T @ Zc + reg, ZW.T @ fz)
    return coef[:-1]


def topk_jaccard(a, b, k=5):
    A = set(np.argsort(-np.abs(a))[:k]); B = set(np.argsort(-np.abs(b))[:k])
    return len(A & B) / len(A | B)


def deletion_auc(f, x, base, phi, steps=None):
    """Area under the score curve when features are removed in decreasing signed attribution towards the
    malicious class (most supporting feature first); lower means more faithful."""
    d = x.shape[1]
    order = np.argsort(-np.asarray(phi))
    masks = np.ones((d + 1, d), np.float32)
    for k in range(1, d + 1):
        masks[k:, order[k - 1]] = 0
    s = f(_masked_batch(x, masks, base))
    return float(np.trapezoid(s, dx=1.0 / d)), s


# ----------------------------------------------------------------------------
# Hypervisor-side window features from flow metadata (no payload, no identities leave the host)
# ----------------------------------------------------------------------------
def _isprivate(ip):
    import ipaddress
    try:
        return ipaddress.ip_address(ip).is_private
    except Exception:
        return False


def _ent_counts(c):
    p = c / c.sum(); return float(-(p * np.log2(p)).sum())


def window_features(d, host, tmin, win=60.0):
    """d: flow records (src_ip, dst_ip, ts_start, label_binary, l4_proto, src_port, dst_port, duration,
    packets, packets_rev, bytes, bytes_rev, tcp_flags, dns_present) involving `host`; returns one row per window."""
    out_ = (d.src_ip.values == host)
    peer = np.where(out_, d.dst_ip.values, d.src_ip.values); pport = np.where(out_, d.dst_port.values, d.src_port.values)
    bo = np.where(out_, d.bytes.values, d.bytes_rev.values); bi = np.where(out_, d.bytes_rev.values, d.bytes.values)
    po = np.where(out_, d.packets.values, d.packets_rev.values); pi = np.where(out_, d.packets_rev.values, d.packets.values)
    up = pd.unique(peer); privmap = dict(zip(up, [_isprivate(x) for x in up]))
    x = pd.DataFrame({'w': ((d.ts_start.values - tmin) // win).astype(np.int64), 'ts': d.ts_start.values, 'peer': peer, 'pport': pport,
                      'outb': out_.astype(np.int8), 'mal': (d.label_binary.values == 'malicious').astype(np.int8),
                      'syn_only': ((d.l4_proto.values == 6) & (d.tcp_flags.values == 2)).astype(np.int8), 'noresp': (pi == 0).astype(np.int8),
                      'tcp': (d.l4_proto.values == 6).astype(np.int8), 'udp': (d.l4_proto.values == 17).astype(np.int8),
                      'icmp': (d.l4_proto.values == 1).astype(np.int8), 'wk': (pport < 1024).astype(np.int8),
                      'peer_priv': pd.Series(peer).map(privmap).values.astype(np.int8),
                      'dns': d.dns_present.fillna(False).values.astype(np.int8),
                      'lbo': np.log1p(np.clip(bo, 0, None)), 'lbi': np.log1p(np.clip(bi, 0, None)),
                      'ldur': np.log1p(np.clip(np.nan_to_num(d.duration.values), 0, None)), 'po': po, 'pi': pi})
    g = x.groupby('w')
    f = g.agg(n_flows=('mal', 'size'), n_peers=('peer', 'nunique'), n_ports=('pport', 'nunique'), out_frac=('outb', 'mean'),
              syn_only=('syn_only', 'mean'), noresp=('noresp', 'mean'), tcp=('tcp', 'mean'), udp=('udp', 'mean'), icmp=('icmp', 'mean'),
              wk_port=('wk', 'mean'), peer_priv=('peer_priv', 'mean'), dns=('dns', 'mean'), lbo_mean=('lbo', 'mean'), lbo_std=('lbo', 'std'),
              lbi_mean=('lbi', 'mean'), lbi_std=('lbi', 'std'), ldur_mean=('ldur', 'mean'), ldur_std=('ldur', 'std'),
              po_mean=('po', 'mean'), pi_mean=('pi', 'mean'), mal_frac=('mal', 'mean'))
    f['peer_ent'] = x.groupby(['w', 'peer']).size().groupby(level=0).agg(lambda c: _ent_counts(c.values))
    f['port_ent'] = x.groupby(['w', 'pport']).size().groupby(level=0).agg(lambda c: _ent_counts(c.values))
    xs = x.sort_values(['w', 'ts']); xs['iat'] = xs.groupby('w').ts.diff(); f['iat_mean'] = xs.groupby('w').iat.mean()
    return f
