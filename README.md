# AURA: göstergelerden arıza tanıma ve hareket önerme

Derin öğrenme dönem projesi. Sabiha Ecem Yılmaz (20240809030), Akdeniz Üniversitesi, Yapay Zekâ ve Veri Mühendisliği.

Simülasyonda bir kavram kanıtı (proof of concept). İki model var:
1. **Tanıma modeli:** son 30 saniyelik 23 göstergeye bakar, uçuş aşamasını ve arızayı tahmin eder (1D-CNN).
2. **Öneri modeli:** son 60 saniyeye bakar, altı pilot hareketinin sonucunu tahmin eder ve birini önerir (3 adet 1D-CNN ile karar ağaçlarının ortalaması).

`report/` içinde rapordaki tablolar ve şekiller var. Demo: `demo/demo_en.html` (İngilizce) ve `demo/demo.html` (Türkçe). Tarayıcıda açın, internet gerekmez (yalnızca tanıma modelini gösterir).

## Hızlı kontrol (birkaç dakika)

Eğitilmiş modeller pakettedir. Python 3.12 veya üstü gerekir; 3.13 ile denendi.

```bash
git clone https://github.com/sabi477/auradeeplearning.git
cd auradeeplearning
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/kontrol.py
```

## Baştan üretme

```bash
FLIGHTS=60 SHIFT=15 EPOCHS=1 ./run_all.sh   # tanıma modeli, kısa deneme (sayılar rapordakinden düşük çıkar)
./run_all.sh                                # tanıma modeli, tam koşu
./run_oneri.sh                              # öneri modeli, 5-6 saat
```

`run_all.sh` paketteki tanıma modelinin, rapor tablolarının ve demonun üzerine yazar. Denemeyi klasörün bir kopyasında yapın.

## Dosyalar

| Dosya | İşi |
|---|---|
| `src/config.py` | Sınıflar, 23 kanal, gürültü, pencere uzunluğu |
| `src/simulate.py` | JSBSim uçuşları, otopilot, arızalar, etiketler |
| `src/data.py`, `src/models.py` | Uçuş bazlı bölme, pencereler; 1D-CNN ve GRU |
| `src/train.py`, `src/evaluate.py`, `src/demo.py` | Tanıma modeli: eğitim, ölçüm ve tablolar, demo |
| `src/extras.py` | Tanıma modeli: random forest, LSTM, evre geçiş gecikmesi, gürültü denemesi |
| `src/dataset2.py`, `src/closedloop2.py` | Öneri modeli: karar verisi, uçuş boyu sınama |
| `src/advisor2.py`, `src/evaluate2.py` | Öneri modeli: ağ, sonuç puanı, elle yazılmış kural |
| `src/v3.py` | Öneri modelinin son sürümü: eğitim, eşik seçimi, test |
| `src/shuffle3.py` | Sonuçları karıştırma kontrolü (`cl_*` verisi gerekir, `run_oneri.sh` üretir) |
| `src/kontrol.py` | Hızlı kontrol |
| `PROTOKOL.md`, `SONUC_v3.md` | Önceden yazılan ölçütler; sonuçlar ve sınırlar |
| `results/` | `reference_*` ve `v3_*`: raporda kullanılan koşuların sayıları |
| `video/` | Videonun slaytları ve konuşma metni (İngilizce) |

## Veri

Bütün uçuşlar simülasyondur, kişisel veri yoktur. Pakette öneri modelinin eğitim, doğrulama ve test verisi bulunur (`data/v2_*.npz`). Tanıma modelinin uçuşları (yaklaşık 120 MB) ve uçuş boyu kayıtlar boyut yüzünden konmadı; betikler bunları aynı tohumlarla yeniden üretir.

## Bilinen sınırlar

- Gerçek uçuş verisi ve pilot değerlendirmesi yok. Tek uçak (Boeing 737) ve tek simülatör kullanıldı.
- Arıza şiddetleri, gürültü ve sonuç puanının ağırlıkları bizim varsayımımızdır.
- Önlenen kayıpların hepsi hız göstergesi arızasındandır; basit bir kural da aynı sayıda uçuşu kurtarır.
- Sekiz ölçütten biri (karıştırma kontrolü) kaldı. Ayrıntı: `SONUC_v3.md`.

Kodda ve bu belgelerde yapay zekâ desteği kullanıldı.
