#!/usr/bin/env bash
# Pack the training data and ml/ scripts for the Kaggle notebook (donaldreith/proxymate-multilabel).
# The notebook expects the scripts at the top of the archive, next to data/.
# Upload the result as a new private Kaggle dataset and attach it to the notebook.
#
#   bash kaggle_job/make_bundle.sh   (run from the ProxyMate folder)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p kaggle_job/bundle
tar czf kaggle_job/bundle/proxymate_bundle.tar.gz \
    data/multilabel data/external/eval_external.csv data/probes_v4.csv \
    -C ml make_multilabel_data.py train_multilabel.py eval_multilabel.py
tar tzf kaggle_job/bundle/proxymate_bundle.tar.gz
