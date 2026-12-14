#!/bin/bash
# Release run: executes the notebooks in the required order and saves their outputs in place.
#   02 (deep models) → 01 (main, with the full Optuna search) → 03 (live test with the new app model)
#   → 01 again, so that its acceptance section (12) reads the live-test result of the same model.
# The models are deterministic, so the second run of 01 reproduces the first one exactly.
# Usage (in this folder, notebooks closed in VS Code):
#   conda activate ml314
#   caffeinate -i bash run_all.sh 2>&1 | tee results/run_all.log
set -e
cd "$(dirname "$0")"

run() {
    echo "$(date '+%Y-%m-%d %H:%M') start $1"
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$1"
    echo "$(date '+%Y-%m-%d %H:%M') done  $1"
}

run 02_deep_models.ipynb
run 01_model_development.ipynb
run 03_live_test.ipynb
run 01_model_development.ipynb
echo "$(date '+%Y-%m-%d %H:%M') ALL DONE"
