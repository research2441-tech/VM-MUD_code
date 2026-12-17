"""Latency and throughput on the evaluation machine (2 vCPU, no GPU): feature extraction, encoder,
classical baseline, encrypted head, explanations; derives how many VMs one core can serve per window."""
import sys, os, json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch
torch.set_num_threads(1)
OUT = os.path.join(RES, 'eff'); os.makedirs(OUT, exist_ok=True)
F = load_iot(); F['host'] = F.host.astype(str); feats = IOT_FEATS; T = 8; d = len(feats)
pred_dir = os.path.join(RES, 'pred_iot_device')
rows = {}
# feature extraction on 1,000,000 flows of one capture (single core)
cols = ['src_ip', 'dst_ip', 'ts_start', 'label_binary', 'l4_proto', 'src_port', 'dst_port', 'duration', 'packets', 'packets_rev',
        'bytes', 'bytes_rev', 'tcp_flags', 'dns_present']
cache = os.path.join(WORK, '.cache', 'iot23')
D = pq.read_table(os.path.join(cache, 'CTU-IoT-Malware-Capture-1-1.parquet'), columns=cols).to_pandas().head(1_000_000)
t0 = time.perf_counter(); fw = window_features(D, '192.168.100.103', D.ts_start.min()); t1 = time.perf_counter()
rows['extract_flows_per_s'] = len(D) / (t1 - t0); rows['extract_windows'] = int(len(fw)); rows['extract_ms_per_window'] = 1000 * (t1 - t0) / len(fw)
rows['flows_per_window_median'] = float(F.loc[F.n_flows > 0, 'n_flows'].median())
z = np.load(os.path.join(pred_dir, 'vmmud_run0.npz')); mu, sd = z['mu'], z['sd']; te = z['te']
X = make_sequences(F, feats, T, mu, sd)
net = build_model(d, T); net.load_state_dict(torch.load(os.path.join(pred_dir, 'vmmud_run0.pt'))); net.eval()
rows['params'] = int(sum(p.numel() for p in net.parameters()))
x1 = torch.tensor(X[te[:1]]); xb = torch.tensor(X[te[:256]])
with torch.no_grad():
    for _ in range(20): net(x1)
    ts_ = []
    for _ in range(300):
        a = time.perf_counter(); net(x1); ts_.append(time.perf_counter() - a)
    rows['encoder_ms_batch1_median'] = 1000 * float(np.median(ts_)); rows['encoder_ms_batch1_p95'] = 1000 * float(np.quantile(ts_, 0.95))
    a = time.perf_counter()
    for _ in range(20): net(xb)
    rows['encoder_ms_per_window_batch256'] = 1000 * (time.perf_counter() - a) / (20 * 256)
# LightGBM reference
mdl = fit_tabular('lgbm', tab_view(X[z['tr']]), F.label.values[z['tr']].astype(int))
xt = tab_view(X[te[:1]]); a = time.perf_counter()
for _ in range(200): mdl.predict_proba(xt)
rows['lgbm_ms_batch1'] = 1000 * (time.perf_counter() - a) / 200
he = json.load(open(os.path.join(RES, 'he', 'he.json')))
packed = [r for r in he if r.get('layout', '').startswith('slot-packed') and r['N'] == 8192][0]
rows['he_packed_ms_per_window'] = packed['enc_ms'] + packed['eval_ms'] + packed['dec_ms']
import glob
E = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(RES, 'gate', 'vmmud', 'expl_test_run*.parquet'))])
rows['shap_ms_median'] = float(E.shap_ms.median()); rows['lime_ms_median'] = float(E.lime_ms.median())
per_window = rows['extract_ms_per_window'] + rows['encoder_ms_per_window_batch256'] + rows['he_packed_ms_per_window']
rows['pipeline_ms_per_window_no_expl'] = per_window
rows['vms_per_core_60s_window'] = int(60000 / per_window)
rows['alert_cost_ms'] = rows['shap_ms_median'] * 2 + rows['lime_ms_median'] * 2
json.dump(rows, open(os.path.join(OUT, 'eff.json'), 'w'), indent=1)
print(json.dumps(rows, indent=1))
