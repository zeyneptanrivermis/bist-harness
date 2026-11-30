# 04 – Çeyreklik Bilanço ve Fiyat Tepkisi Raporu (TUPRS)

> Temel veriler **KAP'ta ilk yayımlanan finansal raporlardan** okunur (`scripts/fetch_fundamentals.py`); her kaydın KAP bildirim numarası vardır. Önceki sürümdeki elle girilmiş örnek rakamlar kaldırıldı. Eğitsel analizdir, yatırım tavsiyesi değildir.

Analiz tarihi 2026-09-10. Sayılar `reports/evidence/fundamental_change_tuprs.json` ve `fundamental_metrics_tuprs.json` dosyalarından gelir (`python scripts/make_report_evidence.py`).

## 1. Soru

2024-01-01 – 2026-09-10 arasında kamuya açıklanan tüm TUPRS çeyreklik tablolarında FAVÖK marjı ve Net Borç/FAVÖK nasıl değişti? Açıklama gününden sonra 1, 5 ve 20 günlük getiri, XU100'e ve sektöre göre ne oldu? İyileşen çeyrekler daha iyi fiyat tepkisi aldı mı?

## 2. Yöntem

- Bir çeyrek, yalnızca `kap_disclosure_date` gününden sonra bilinir. Giriş, açıklama gününü izleyen **işlem günü (t+1)**; getiri bu girişten 1, 5 ve 20 işlem günü sonra ölçülür.
- Anormal getiri (`car_xu100_*`): hissenin aynı pencerede XU100'e göre fazla getirisi. Sektör sepetine göre fark (`car_sector_*`, `Fwd_{h}d_Sector_CAR`) akranı olan hisselerde hesaplanır; sepet, aynı giriş gününden başlayan akran getirilerinin ortalamasıdır ve analiz tarihinden sonrasına bakmaz. Akranı olmayan hissede alan boş kalır, uydurulmaz. Bu raporun örneği TUPRS'tir; sektörde tek hisse olduğu için sektör alanları boştur (bkz. §3).
- `improving` = FAVÖK marjı önceki çeyreğe göre **arttı** ve Net Borç/FAVÖK **azaldı** ya da şirket net nakitte. (Net nakitte FAVÖK büyüdükçe oran sıfıra yaklaşır; bunu kötüleşme saymak yanlış olurdu.)
- İkinci ve üçüncü çeyrek, şirketin açıkladığı üç aylık sütundur; birinci çeyrek yıl başından itibaren sütunudur. Dördüncü çeyrek açıklanmaz: yıl eksi dokuz ay, dokuz ay TÜİK TÜFE ile aralık satın alma gücüne taşınarak (TMS 29). Aynı formül ikinci ve üçüncü çeyrekte açıklanan hasılatı %0,00 medyan hatayla üretir.
- FAVÖK = brüt kâr − pazarlama − genel yönetim − Ar-Ge + amortisman. Net borç = finansal borçlanmalar − nakit − kısa vadeli finansal yatırımlar.
- Açıklamadan sonra yeterli işlem günü geçmemiş pencereler ortalamalardan çıkarılır.

## 3. Bulgular (10 çeyrek, 2024Q1 – 2026Q2)

| Çeyrek | KAP açıklaması | Bildirim | Hasılat (milyar TL, dönem sonu satın alma gücü) | FAVÖK marjı | ND/FAVÖK (yıllıklandırılmış) | İyileşti mi | CAR XU100 1g | 5g | 20g |
|---|---|---|---|---|---|---|---|---|---|
| 2024Q1 | 2024-05-22 | [1289777](https://www.kap.org.tr/tr/Bildirim/1289777) | 165,5 | %5,7 | −1,36 | hayır (önceki çeyrek yok) | %+0,0 | %−2,0 | %−10,6 |
| 2024Q2 | 2024-08-05 | [1321133](https://www.kap.org.tr/tr/Bildirim/1321133) | 190,7 | %6,7 | −1,08 | evet | %+1,7 | %+2,3 | %+3,4 |
| 2024Q3 | 2024-11-05 | [1353828](https://www.kap.org.tr/tr/Bildirim/1353828) | 196,2 | %7,6 | −0,96 | evet | %−0,6 | %−3,7 | %−6,0 |
| 2024Q4 | 2025-02-17 | [1393446](https://www.kap.org.tr/tr/Bildirim/1393446) | 173,5 | %4,6 | −1,69 | hayır | %−1,8 | %−0,4 | %+2,5 |
| 2025Q1 | 2025-04-29 | [1431089](https://www.kap.org.tr/tr/Bildirim/1431089) | 158,6 | %6,2 | −0,66 | evet | %−0,9 | %+0,6 | %+0,1 |
| 2025Q2 | 2025-07-29 | [1467923](https://www.kap.org.tr/tr/Bildirim/1467923) | 183,2 | %7,6 | −0,88 | evet | %+1,2 | %−1,4 | %−3,3 |
| 2025Q3 | 2025-10-31 | [1510162](https://www.kap.org.tr/tr/Bildirim/1510162) | 220,7 | %9,0 | −0,94 | evet | %−4,1 | %+1,4 | %−0,4 |
| 2025Q4 | 2026-02-06 | [1554106](https://www.kap.org.tr/tr/Bildirim/1554106) | 206,0 | %6,9 | −1,00 | hayır | %−2,2 | %−1,9 | %+22,1 |
| 2026Q1 | 2026-05-06 | [1602029](https://www.kap.org.tr/tr/Bildirim/1602029) | 258,3 | %6,1 | −1,18 | hayır | %−0,4 | %+0,4 | %−0,8 |
| 2026Q2 | 2026-08-04 | [1643116](https://www.kap.org.tr/tr/Bildirim/1643116) | 386,4 | %14,1 | −0,60 | evet | %+5,1 | %+12,7 | %+26,6 |

FAVÖK marjı %5,7'den (2024Q1) %14,1'e (2026Q2) çıktı; en düşük %4,6 (2024Q4). Şirket bütün dönem boyunca net nakitte.

**Sektör karşılaştırması yapılamadı:** TUPRS'in evrende sektör arkadaşı yok, `car_sector_*` alanları boş.

## 4. "İyileşen çeyrekler daha iyi tepki aldı mı?"

| Grup | Çeyrek | 1g | 5g | 20g |
|---|---|---|---|---|
| İyileşen | 6 | %+0,41 | %+1,96 | %+3,41 |
| Diğer | 4 | %−1,10 | %−0,98 | %+3,29 |

Kısa ufukta iyileşen çeyrekler daha iyi görünüyor, 20 günde fark yok. **Bu fark sağlam değil:**
- "Diğer" grubundaki 2024Q1'in önceki çeyreği yok; çıkarınca diğer grup 3 çeyrek: 1g %−1,48, 5g %−0,64, 20g %+7,93.
- İyileşenlerin farkını tek çeyrek yaratıyor: 2026Q2 (20g %+26,6). Onu çıkarınca iyileşenler 1g %−0,54, 5g %−0,18, 20g %−1,23.
- Bu kadar az çeyrekte anlamlılık testi yapmak mümkün değil. Sonuç ilişkidir, nedensellik değildir.

Araç durumu: `WATCH`.

## 5. Sınırlamalar

- Tek hisse, 10 çeyrek. Gerçek veri altı hisse için var (ASELS, BIMAS, FROTO, MAVI, THYAO, TUPRS); diğerlerinde araç kayıt olmadığını söyler. KAP indirme sınırı nedeniyle kalan hisseler eklenmedi.
- Çeyrekler kendi dönem sonu satın alma gücündedir; hasılat düzeyleri çeyrekler arasında doğrudan karşılaştırılmaz, oranlar (marj, ND/FAVÖK) karşılaştırılır. Dördüncü çeyrek hesaplanmıştır, şirketçe açıklanmamıştır.
- FROTO 2024Q1 bildiriminin birim başlığı yanlıştır (bin TL değerlere "1.000.000 TL" yazılmış); toplam varlıkların diğer dönemlerle karşılaştırılmasıyla düzeltilir.
- CAR yalnızca XU100'ü kontrol eder; bilanço etkisi diğer haberlerden ayrılamaz.
- Adaptör eski örnek temel verilerle üretilen kayıtlarla eğitildi; cevaptaki sayılar araç çıktısından geldiği için yeni veriyle çalışır.
