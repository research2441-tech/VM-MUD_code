#!/bin/bash
# Full pipeline, one step at a time (two CPU cores; parallel jobs oversubscribe them).
set -eu
export CS_WORKDIR=${CS_WORKDIR:-$(pwd)}
export REPS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python prepare_data.py
python exp_main.py iot device
python select_encoder.py
python exp_main.py malmem family
python exp_main.py iot time lgbm,rf,transformer,vmmud
python exp_main.py iot random lgbm,rf,transformer,vmmud
python exp_main.py malmem random lgbm,rf,transformer,vmmud
OMP_NUM_THREADS=1 python exp_gate_replay.py 0,1,2,3,4 vmmud
OMP_NUM_THREADS=1 python exp_gate_replay.py 0,1,2,3,4 lgbm
python exp_he.py
python exp_privacy.py 0,1,2
python exp_fl.py 0,1,2
python exp_beth.py
python exp_efficiency.py
python analyze_main.py
python analyze_gate.py
python collect_values.py
python make_figs.py
