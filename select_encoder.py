"""Select the deep encoder variant using validation devices only (no test windows are read).

For each run, the validation windows come from training-fold devices that are disjoint from the test
devices. The variant with the highest mean validation MCC across the ten device-disjoint runs is kept."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmmud_lib import *
F = load_iot()
pdir = os.path.join(RES, 'pred_iot_device')
variants = ['vmmud', 'abl_noattn', 'abl_nocnn', 'abl_nolstm', 'abl_T1']
rows = []
for v in variants:
    for run in range(10):
        p = os.path.join(pdir, f'{v}_run{run}.npz')
        if not os.path.exists(p):
            continue
        z = np.load(p); va = z['va']; yva = F.label.values[va]
        m = metrics(yva, z['pva'], float(z['thr']))
        rows.append(dict(variant=v, run=run, val_mcc=m['mcc'], val_prauc=m['pr_auc']))
D = pd.DataFrame(rows)
S = D.groupby('variant')[['val_mcc', 'val_prauc']].agg(['mean', 'std']).round(4)
print(S.to_string())
best = D.groupby('variant').val_mcc.mean().idxmax()
json.dump(dict(selected=best, table=D.groupby('variant').val_mcc.mean().to_dict()), open(os.path.join(RES, 'encoder_selection.json'), 'w'), indent=1)
print('selected', best)
