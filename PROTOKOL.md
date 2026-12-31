# Karar modeli v2: test açılmadan önce yazılan protokol (29 Aralık 2026)

## Veri setleri (hepsi yeni uçuş, tohum aralıkları ayrık, arızalar dengeli)
| Set | Tohum | Ne için |
|---|---|---|
| train | 600000+ | Ağırlıkları öğrenmek |
| val | 700000+ | Erken durdurma, model ve eşik seçimi |
| test | 800000+ | YALNIZCA bir kez, en sonda |
| shift | 900000+ | YALNIZCA bir kez: görülmemiş sert hava + görülmemiş otopilot ayarı |

Normalleştirme yalnızca train'den hesaplanır. Aynı uçuş iki sette bulunamaz.

## Kabul ölçütleri (danışman bütün uçuş boyunca 10 saniyede bir çalışır)
1. Test: "devam et"te kaybedilen uçuşların en az %80'i kurtulur.
2. Test: "devam et"te sağ kalan uçuşların en çok %1'i öneri yüzünden kaybedilir.
3. Test: sağlam uçuşların en çok %10'unda gereksiz öneri çıkar.
4. Test: ortalama sonuç puanı "devam et"ten iyidir (eşli %95 güven aralığı sıfırı içermez).
5. Test: ortalama sonuç puanı elle yazılmış, eşikleri val'de ayarlanmış kuraldan iyidir (aynı koşul).
6. Shift: en az %70 kurtarma, en çok %2 zarar, en çok %20 gereksiz öneri.
7. Sonuçlar karıştırılarak eğitilen model kurtarma sağlamamalı (en çok %20).
8. Puan ağırlıkları yarıya/iki katına çıkınca 1. ve 2. ölçüt yine sağlanmalı (karar anı testi).

Test açıldıktan sonra model veya eşik değiştirilmez. Değiştirilirse yeni bir test seti üretilir.

## Kilitlenen seçim (test açılmadan önce, 29 Aralık 2026 18:40)
Ana model: `mix` (3 derin ağ + ağaç modelinin ortalaması), öneri 2 kez üst üste çıkınca verilir, eşikler `results/v2_select.json`.
Ölçütler yalnızca bu modele uygulanır. `cnn` ve `boost_mis` bilgi için ayrıca raporlanır.
Not: kural da aynı val uçuşlarında, aynı gereksiz öneri sınırıyla ayarlandı.

## v2 sonucu ve v3 planı (test açıldıktan SONRA yazıldı, 29 Aralık 2026 19:10)
v2 normal testte 1-5, 7 ve 8. ölçütleri geçti. 6. ölçütten KALDI: sert havada sağlam uçuşların %96'sında gereksiz öneri verdi.
v3: eğitime ve val'e sert hava eklenir (rüzgâr 20-55 kt, normal otopilot ayarı). v2 test ve shift setleri artık görülmüştür, v3 için kullanılmaz.
Yeni kapalı setler: `test3` (840000+, normal) ve `shift3` (930000+, sert hava + eğitimde hiç görülmeyen otopilot ayarı).
Ölçütler ve sınırlar aynen kalır. 6. ölçüt artık "görülmemiş hava"yı değil, "eğitimde görülen sert hava + görülmemiş otopilot"u ölçer.
v3 de kalırsa sonuç "kaldı" diye yazılır.

## v3 kilitlenen seçim (test3 ve shift3 açılmadan önce, 29 Aralık 2026 21:15)
Ana model: `mix` (val + sert val ortalama puanı en iyi olan). Eşikler `results/v3_select.json`. Ölçütler ana modele uygulanır.
`cnn_mis` (derin ağ) ve diğer adaylar bilgi için ayrıca raporlanır. Kural da aynı sınırla yeniden ayarlandı.

## v3 sonucu
1-6 ve 8. ölçütler geçti, 7. ölçüt kaldı. Ayrıntı: `SONUC_v3.md`.
