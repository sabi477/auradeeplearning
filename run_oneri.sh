#!/usr/bin/env bash
# Öneri modelini (v3) baştan üretir: veri -> eğitim -> eşik seçimi -> test. İki çekirdekte 5-6 saat sürer.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
[ ! -f results/v3_final.json ] || { echo "results/v3_final.json var. Test bir kez açılır; baştan üretmek için önce bu dosyayı ve results/v3_select.json dosyasını başka yere taşıyın."; exit 1; }
python src/dataset2.py val 500; python src/dataset2.py train 2000; python src/dataset2.py trainh 1000; python src/dataset2.py test3 500
python src/closedloop2.py silent val 500; python src/closedloop2.py healthy val 300; python src/closedloop2.py healthy train 600
python src/closedloop2.py silent valh 300; python src/closedloop2.py healthy valh 200; python src/closedloop2.py healthy trainh 400
python src/closedloop2.py silent test3 500; python src/closedloop2.py silent shift3 300
python src/v3.py train; python src/v3.py select; python src/v3.py final
