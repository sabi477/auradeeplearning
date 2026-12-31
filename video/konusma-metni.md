# Video konuşma metni

Toplam yaklaşık 4:30.

## 0:00 Slayt 1: Başlık

Makaledeki yeri: Özet

Uçakta bir arıza çıkınca, bir model bunu göstergelerden anlayıp pilota ne yapacağını önerebilir mi? Bu projede bunu denedim.

## 0:10 Slayt 2: Çıkış noktamız

Makaledeki yeri: Introduction

Kokpitte çok sayıda gösterge var. Uyarılar genelde tek bir değer sınırı aşınca çalışıyor. Ama bazı arızalarda her değer tek başına normal görünüyor. Sorun, değerler birlikte okununca anlaşılıyor. Bunu pilot, yoğun bir anda kafasında yapıyor. 2001’de Air Transat 236 uçuşunda yakıt kaçağı geç anlaşıldı ve iki motor da durdu.

## 0:35 Slayt 3: Amaç

Makaledeki yeri: Introduction, Acknowledgment

AURA, bu sorun için ekipçe geliştirdiğimiz bir kokpit arayüzü. İlk sürümünü bildiri olarak yayımladık. O sürüm elle yazılmış kurallarla çalışıyordu. Bu projede kuralların yerine öğrenen bir model denedim. Model yalnızca öneri veriyor, kararı pilot veriyor.

## 0:55 Slayt 4: Örnek

Makaledeki yeri: Introduction

Bir örnek: hızı ölçen boru tıkanıyor. Gösterge yavaşladığımızı söylüyor, uçak ise hızlanıyor. Yalnızca hız göstergesine bakan yanılır. İki değere birlikte bakan sorunu görür.

## 1:05 Slayt 5: Proof of concept

Makaledeki yeri: Introduction (katkılar)

Bu bir ürün değil, fikrin denemesi. Üç katkısı var. Birincisi, uçuş evresi ve arıza etiketi birlikte olan yeni bir veri seti. İkincisi, evreyi ve arızayı birlikte tanıyan, ne kadar emin olduğu da ölçülen bir model. Üçüncüsü, altı pilot hareketinin sonucunu öğrenip birini öneren ikinci bir model.

## 1:30 Slayt 6: Yöntem

Makaledeki yeri: Data

İki etiketin birlikte olduğu açık bir veri seti bulamadım. Bu yüzden JSBSim simülatöründe 800 uçuş ürettim ve çoğunda bir arıza başlattım. Arızayı program başlattığı için etiketler kesin. 560 uçuşla eğittim, 120 uçuşla ayar yaptım, 120 uçuşla da test ettim. Sert hava için ayrıca 150 uçuş ürettim.

## 1:55 Slayt 7: Teknik özellikler

Makaledeki yeri: Method

Birinci model son 30 saniyeye bakıyor, evreyi ve arızayı söylüyor. İkinci model son 60 saniyeye bakıyor. Bunu eğitmek için aynı uçuşu altı kola ayırdım. Her kolda başka bir hareket yaptım ve uçuşun nasıl bittiğini kaydettim.

## 2:15 Slayt 8: Sonuç 1: Sorun ne?

Makaledeki yeri: Results: Failure Recognition, Tablo I ve II, Şekil 2

Kusursuz puan 1. Elle yazılmış kurallar 0,50 aldı ve 94 arızanın 39’unu kaçırdı. Öğrenen yöntemlerin hepsi 0,87 ve üstünde. Tek modeller içinde en iyisi yaklaşık 0,90 ile 1D-CNN. Gradient boosting çok yakın, ama saatte ikiden fazla yanlış alarm veriyor. 1D-CNN ise 20 saatte bir. Sert havada sıra değişiyor: gradient boosting öne geçiyor ve iki modelde de yanlış alarm çok artıyor. En zor arıza yavaş kayan yükseklik göstergesi, bunun yalnızca yüzde 16’sını tanıdık. Pencere süresini 10, 30 ve 60 saniye yaptığımda ise sonuç az değişti.

## 2:55 Slayt 9: Demo

Makaledeki yeri: Results: Failure Recognition

Burada motor duruyor, model bir saniyede fark ediyor. Burada hız göstergesi bozuluyor, bu yaklaşık 25 saniye sürüyor. Model emin değilse uyarı vermiyor.

## 3:20 Slayt 10: Sonuç 2: Ne yapmalı?

Makaledeki yeri: Results: Action Recommendation, What Did Not Work, Tablo IV

Öneri modelini 500 yeni uçuşta denedim. Öneri olmasa 79 uçuş kaybediliyordu, modelle hepsi kurtuldu. Ama basit bir kural da hepsini kurtardı. Modelin farkı ortalama ceza puanında: modelde 20,6, kuralda 24,1. Düşük olan daha iyi. İşe yaramayan şeyler de oldu. Önceki sürüm, sert havada arızasız uçuşların yüzde 96’sında gereksiz öneri verdi. Eğitime sert hava ekleyince bu, 75 uçuşta 1’e indi. Bir de sonuçları karıştırıp modeli bilerek yanlış eğittim. Başarısız olması gerekiyordu, ama 52 uçuşun 23’ünü kurtardı. Yani bu kontrol geçmedi. Bunu makalede de yazdım.

## 4:05 Slayt 11: Kapanış ve gelecek

Makaledeki yeri: Discussion, Conclusion

Özetle, fikir simülasyonda umut verici, ama gerçek uçuşa hazır değil. Tek uçak ve tek simülatör kullandım, pilotlarla deneme yapmadım. Sırada hibrit veri var, yani simülasyon ile gerçek uçuş verisini birlikte kullanmak. Gerçek veride iki etiket birlikte olmayabilir, o zaman modeli parça parça test edebiliriz. Sonra da pilotların önerileri değerlendirmesini istiyoruz. İzlediğiniz için teşekkürler.
