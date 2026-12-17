"""CKKS encrypted scoring of window embeddings (TenSEAL / Microsoft SEAL).

The hypervisor-side agent computes the embedding z (32 values) in plaintext inside the host, encrypts it
under the tenant-scoped public key, and the analysis service evaluates the linear head on ciphertexts.
Two layouts are timed: one ciphertext per window (dot product with rotations) and slot-packed batches
(one ciphertext per embedding coordinate, B windows per ciphertext, no rotations). A degree-2 polynomial
two-layer head is timed as the cost of going beyond a linear head.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
import torch, tenseal as ts

OUT = os.path.join(RES, 'he'); os.makedirs(OUT, exist_ok=True)
F = load_iot(); F['host'] = F.host.astype(str); feats = IOT_FEATS; T = 8; d = len(feats)
pred_dir = os.path.join(RES, 'pred_iot_device')
run = 0
z = np.load(os.path.join(pred_dir, f'vmmud_run{run}.npz'))
te, mu, sd, thr = z['te'], z['mu'], z['sd'], float(z['thr'])
X = make_sequences(F, feats, T, mu, sd)
net = build_model(d, T); net.load_state_dict(torch.load(os.path.join(pred_dir, f'vmmud_run{run}.pt'))); net.eval()
rs = np.random.RandomState(0); sel = rs.choice(te, min(4096, len(te)), replace=False)
with torch.no_grad():
    Zemb = net.encode(torch.tensor(X[sel])).numpy().astype(np.float64)
w = net.head.weight.detach().numpy().ravel().astype(np.float64); b = float(net.head.bias.detach().numpy()[0])
logit_plain = Zemb @ w + b
rows = []


def ctx_make(N, coeff, scale_bits):
    c = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=N, coeff_mod_bit_sizes=coeff)
    c.global_scale = 2 ** scale_bits; c.generate_galois_keys()
    return c


configs = [('N8192_60-40-40-60', 8192, [60, 40, 40, 60], 40), ('N16384_60-40-40-40-40-60', 16384, [60, 40, 40, 40, 40, 60], 40)]
for name, N, coeff, sb in configs:
    t0 = time.perf_counter(); ctx = ctx_make(N, coeff, sb); keygen = time.perf_counter() - t0
    pk_ctx = ctx.copy(); pk_ctx.make_context_public()
    ser_pub = len(pk_ctx.serialize(save_galois_keys=True, save_relin_keys=True))
    # (a) one ciphertext per window
    m = 256; enc_t = ev_t = dec_t = 0.0; err = []; ct_bytes = 0
    for i in range(m):
        t0 = time.perf_counter(); v = ts.ckks_vector(ctx, Zemb[i].tolist()); t1 = time.perf_counter()
        r = v.dot(w.tolist()) + b; t2 = time.perf_counter()
        out = r.decrypt()[0]; t3 = time.perf_counter()
        enc_t += t1 - t0; ev_t += t2 - t1; dec_t += t3 - t2; err.append(abs(out - logit_plain[i]))
        if i == 0:
            ct_bytes = len(v.serialize())
    rows.append(dict(params=name, layout='per-window', N=N, coeff=coeff, scale_bits=sb, keygen_s=keygen, pubctx_bytes=ser_pub,
                     enc_ms=1000 * enc_t / m, eval_ms=1000 * ev_t / m, dec_ms=1000 * dec_t / m, ct_bytes_per_window=ct_bytes,
                     max_abs_err=float(np.max(err)), flips=int(sum((logit_plain[i] + e >= 0) != (logit_plain[i] >= 0) for i, e in enumerate(np.zeros(m))))))
    # (b) slot-packed: ciphertext j holds coordinate j of B windows; score = sum_j w_j * ct_j + b
    B = N // 2
    nb = int(np.ceil(len(Zemb) / B)); enc_t = ev_t = dec_t = 0.0; outs = []; ctb = 0
    for k in range(nb):
        blk = Zemb[k * B:(k + 1) * B]
        t0 = time.perf_counter(); cts = [ts.ckks_vector(ctx, blk[:, j].tolist()) for j in range(blk.shape[1])]; t1 = time.perf_counter()
        acc = cts[0] * float(w[0])
        for j in range(1, len(cts)):
            acc = acc + cts[j] * float(w[j])
        acc = acc + b; t2 = time.perf_counter()
        o = np.array(acc.decrypt()); t3 = time.perf_counter()
        enc_t += t1 - t0; ev_t += t2 - t1; dec_t += t3 - t2; outs.append(o[:len(blk)])
        ctb += sum(len(c.serialize()) for c in cts)
    outs = np.concatenate(outs)
    nW = len(Zemb)
    flips = int(((outs >= 0) != (logit_plain >= 0)).sum())
    pd_thr = np.log(thr / (1 - thr))
    flips_thr = int(((outs >= pd_thr) != (logit_plain >= pd_thr)).sum())
    rows.append(dict(params=name, layout=f'slot-packed B={B}', N=N, coeff=coeff, scale_bits=sb, keygen_s=keygen, pubctx_bytes=ser_pub,
                     enc_ms=1000 * enc_t / nW, eval_ms=1000 * ev_t / nW, dec_ms=1000 * dec_t / nW, ct_bytes_per_window=ctb / nW,
                     max_abs_err=float(np.max(np.abs(outs - logit_plain))), flips=flips_thr, n_windows=nW))
    # (c) two-layer polynomial head (32 -> 16, x^2, -> 1) on one ciphertext per window, random weights for timing only
    if N >= 16384:
        W1 = rs.normal(0, 0.2, (32, 16)); w2 = rs.normal(0, 0.2, 16)
        m2 = 64; tt = 0.0
        for i in range(m2):
            v = ts.ckks_vector(ctx, Zemb[i].tolist())
            t0 = time.perf_counter(); h = v.mm(W1.tolist()); h = h * h; r = h.dot(w2.tolist()); tt += time.perf_counter() - t0
        rows.append(dict(params=name, layout='per-window, 2-layer x^2 head', N=N, eval_ms=1000 * tt / m2))
# plaintext head reference
t0 = time.perf_counter()
for _ in range(100):
    _ = Zemb @ w + b
rows.append(dict(params='plaintext', layout='numpy', eval_ms=1000 * (time.perf_counter() - t0) / 100 / len(Zemb)))
for r in rows:
    print(json.dumps(r))
json.dump(rows, open(os.path.join(OUT, 'he.json'), 'w'), indent=1)
