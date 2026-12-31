#!/usr/bin/env bash
# Tüm hattı baştan çalıştırır: veri -> eğitim -> metrik/şekil/tablo -> demo
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python src/simulate.py --flights "${FLIGHTS:-800}" --shift-flights "${SHIFT:-150}"
python src/train.py --epochs "${EPOCHS:-8}"
python src/evaluate.py
python src/extras.py
python src/demo.py
echo "Bitti. results/metrics.json, report/ ve demo/demo.html güncellendi."
