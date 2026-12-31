# Karar modeli v3: sonuç (29 Aralık 2026)

Model göstergelerin son 60 saniyesine bakar, 6 pilot hareketinin her birinin sonucunu tahmin eder ve en iyisini önerir. "Şu arızada şunu yap" kuralı içermez. Ana model, 3 derin ağ ile ağaç modelinin ortalamasıdır.

## Veri setleri (ortak uçuş: 0)
| Set | İçerik | Ne için |
|---|---|---|
| Eğitim | 1805 normal + 763 sert hava senaryosu, 1000 sağlam uçuştan 4000 pencere | Öğrenme |
| Doğrulama | 500 normal + 300 sert hava uçuşu, 500 ek sağlam uçuş; erken durdurma için 584 pencere | Eşik ve model seçimi |
| Test (test3) | 500 uçuş, normal hava | Bir kez açıldı |
| Zor test (shift3) | 300 uçuş, sert hava + eğitimde olmayan otopilot ayarı | Bir kez açıldı |

7. ve 8. ölçüt için test3 tohumlarından 438 karar anı kullanıldı.

## Ölçütler
| # | Ölçüt | Sınır | Sonuç | |
|---|---|---|---|---|
| 1 | Kurtarılan uçuş | en az %80 | 79/79 | geçti |
| 2 | Öneri yüzünden kayıp | en çok %1 | 0/421 | geçti |
| 3 | Sağlam uçuşta gereksiz öneri | en çok %10 | 2/125 (%1,6) | geçti |
| 4 | "Devam et"ten iyi puan | aralık > 0 | 20,2 [17,1; 23,6] | geçti |
| 5 | Elle yazılmış kuraldan iyi puan | aralık > 0 | 3,6 [2,9; 4,2] | geçti |
| 6 | Zor test | %70 / %2 / %20 | 46/47, 0/253, 1/75 | geçti |
| 7 | Karıştırılmış sonuçla eğitilen model kurtaramamalı | en çok %20 | 23/52 (%44) | **KALDI** |
| 8 | Puan ağırlıkları yarıya/iki katına | 1 ve 2 sağlansın | en az 48/52, 0 zarar | geçti |

### 7. ölçüt neden kaldı?
Test açıldıktan sonra dört karıştırmaya bakıldı: 23, 19, 3 ve 3 kurtarma (52'de). Karışık model hız arızasında kayıp olasılığını %5-9 sanıyor, gerçek derin ağ %84 veriyor. "Yedek hız" bütün veride ortalama en iyi hareket olduğu için ve eşiği çok düşük kaldığı için karışık model bazen doğru hareketi şansa öneriyor. Yani kontrol iyi tasarlanmamış. Bu açıklama sonradan yapıldı, ölçüt "kaldı" olarak kalır.

## Sınırlar
- Kayıpların tamamı hız göstergesi arızasından geliyor. Bu arızada elle yazılmış basit kural da aynı sayıda uçuşu kurtarıyor (79/79 ve 46/47). Modelin farkı kurtarmada değil, diğer arızalardaki sonuç puanında.
- Altimetre arızasında normal testte 42 uçuşun 17'sinde, zor testte 25'in 19'unda öneri çıkmıyor.
- Hız arızasında öneri ortanca 37 saniyede geliyor (zor testte 43).
- Arızalı uçuşlarda 375'te 8 öneri arıza başlamadan önce verildi (zor testte 225'te 4).
- Otopilot yanlış hıza körü körüne güveniyor. Gerçek pilot güvenmeyebilir, "devam et" bu yüzden fazla kötü görünür.
- Sonuç puanının ağırlıkları bizim varsayımımız. Pilot onayı yok.
- Tek uçak (JSBSim 737), tek simülatör, gerçek uçuş verisi yok.
- v2 ilk testte sert havada kaldı (%96 gereksiz öneri). v3 bunu görüp eğitime sert hava eklendikten sonra yapıldı ve yeni test setleriyle ölçüldü.

## Yeniden üretme
`./run_oneri.sh`. İki çekirdekte 5-6 saat sürer.
