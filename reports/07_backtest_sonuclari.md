# 07 – Backtest Sonuçları ve Benchmark Karşılaştırması

Analiz tarihi 2026-09-10, dönem 2024-01-02 – 2026-09-10, 30 hisse. Sayılar `reports/evidence/strategy_variants.csv` dosyasından gelir:

```bash
python scripts/run_strategy_variants.py
```

Eğitsel backtest etiketleridir; geçmiş performans gelecek için garanti değildir, yatırım tavsiyesi değildir.

## 1. Yöntem

- **Strateji varyantları (A–E)** (`src/strategies/variants.py`), her biri bir öncekinin üzerine koşul ekler, "ya hep ya hiç" nakit/uzun mantığıyla:
  - **A** teknik: Supertrend yukarı **ve** MACD histogramı > 0.
  - **B** + sektör: A ve hissenin 20 günlük getirisi grup medyanından 5 puandan fazla geride değil.
  - **C** + temel: B ve son açıklanan çeyrekte FAVÖK marjı düşmedi ve kaldıraç artmadı.
  - **D** + makro: C ve son 20 işlem gününde USD/TRY %8'den fazla artmadı.
  - **E** + haber: D ve son 5 işlem gününde hissede olumsuz haber yok.
- **Zamanlama:** t günü sinyali en erken t+1'de uygulanır (ileri bakış yok). Hepsi analiz tarihinde kesilmiş veriyle çalışır.
- **Maliyet:** her işlemde %0,10 komisyon ve %0,05 kayma (varsayılan oranlar, `src/config.py`).
- **Benchmarklar:** XU100 endeksi (aynı dönemde **%+88,8**) ve hissenin kendi **al-tut** getirisi. `A − XU100` sütunu strateji getirisi eksi XU100 getirisidir (alfa tanımımız; risk düzeltmesi yoktur).
- **Sharpe:** yıllık %40 risksiz faiz varsayımıyla hesaplanır (`risk_free_rate=0.40`). Bu yüzden getirisi bu seviyenin altında kalan her strateji **negatif** Sharpe verir; negatif Sharpe tek başına "kayıp" demek değildir.
- **Eksik katmanlar:** bir katman için veri yoksa o katman sessizce geçer ve `flags` ile belirtilir (aşağıdaki tabloda "eksik katman"). Böylece bir varyant, verisi olmadığı hâlde "temel" diye sunulmaz.

## 2. Katmanlar gerçekte ne kadar çalıştı?

| Katman | Verisi olan hisse | Sonuç |
|---|---|---|
| B (sektör) | 12 / 30 (yalnızca sektöründe 2+ hisse olan) | 12 hissede A'dan farklı sinyal üretir |
| C (temel) | 6 / 30 (ASELS, BIMAS, FROTO, MAVI, THYAO, TUPRS; KAP raporlarından) | Altısında da B'den farklı sinyal üretir (A'dan farklı toplam 15 hisse) |
| D (makro) | 30 / 30 (USD/TRY) | **Hiçbir hissede C'den farklı sinyal üretmedi:** USD/TRY'nin 20 günlük en büyük artışı %4,8, %8 eşiği hiç aşılmadı |
| E (haber) | **0 / 30** (haber dosyası boş) | E, D ile **birebir aynı**; fiilen ayrı bir varyant değil |

Sonuç: **E'nin haber katmanı henüz hiçbir şey ölçmüyor**, D'nin makro filtresi de bu dönemde sinyali değiştirmedi. Pratikte yalnızca A, B ve C farklıdır.

## 3. Varyant özeti (30 hisse)

| Varyant | Medyan getiri | Ortalama getiri | Medyan al-tut | Medyan Sharpe | Medyan azami kayıp | Medyan isabet | Medyan işlem | Al-tut'u geçen | XU100'ü geçen |
|---|---|---|---|---|---|---|---|---|---|
| A | %12,7 | %24,7 | %85,2 | −1,15 | %−27,8 | %40,7 | 19,5 | 4 / 30 | 3 / 30 |
| B | %12,0 | %19,7 | %85,2 | −1,21 | %−26,4 | %41,6 | 20,0 | 4 / 30 | 2 / 30 |
| C | %12,0 | %12,0 | %85,2 | −1,41 | %−26,4 | %43,3 | 19,5 | 3 / 30 | 1 / 30 |
| D | %12,0 | %12,0 | %85,2 | −1,41 | %−26,4 | %43,3 | 19,5 | 3 / 30 | 1 / 30 |
| E | %12,0 | %12,0 | %85,2 | −1,41 | %−26,4 | %43,3 | 19,5 | 3 / 30 | 1 / 30 |

**Ana sonuç:** hiçbir varyant al-tut'u ya da XU100'ü sistematik biçimde geçmiyor. Medyan strateji getirisi %12 civarında iken medyan al-tut %85, XU100 %88,8. A'da al-tut'u geçen hisseler: SASA, OYAKC, ARCLK, MAVI. A'nın XU100'ü geçtiği 3 hisse: ASELS, GUBRF, AKSEN. Ek katmanlar (B–E) A'ya göre iyileşme getirmedi: medyan getiri %12,7'den %12,0'ye, medyan Sharpe −1,15'ten C'de −1,41'e indi. (Önceki sürümde CCOLA da sayılıyordu; bu, düzeltilmemiş bölünmenin al-tut getirisini %−84 göstermesinden kaynaklanıyordu.)

**Örnek dışı dilim (2026-01-01 sonrası, 30 hisse medyanı):**

| Varyant | Medyan getiri | Medyan al-tut | Medyan Sharpe | Medyan işlem |
|---|---|---|---|---|
| A | %1,5 | %12,7 | −1,30 | 5,0 |
| B | %2,1 | %12,7 | −1,40 | 5,5 |
| C, D, E | %2,1 | %12,7 | −1,37 | 4,5 |

Örnek dışı dilimde de al-tut'un gerisindeler. Bu dilim kısa (yaklaşık 8 ay, hisse başına 5–6 işlem), istatistiksel güç düşüktür.

## 4. Hisse bazında sonuçlar (al-tut getirisine göre sıralı)

| Hisse | A getiri | E getiri | Al-tut | A − XU100 | A Sharpe | A azami kayıp | A işlem | Eksik katman |
|---|---|---|---|---|---|---|---|---|
| ASELS | %294.9 | %76.8 | %752.2 | %206.1 | 0.79 | %-22.1 | 20 | haber yok; sektör yok |
| TUPRS | %44.3 | %24.2 | %278.9 | %-44.5 | -0.83 | %-20.9 | 22 | haber yok; sektör yok |
| EKGYO | %-7.1 | %-7.1 | %207.3 | %-95.9 | -1.12 | %-31.6 | 19 | temel yok; haber yok; sektör yok |
| MPARK | %32.2 | %32.2 | %202.6 | %-56.6 | -0.84 | %-26.0 | 16 | temel yok; haber yok; sektör yok |
| BIMAS | %-10.0 | %-24.2 | %200.1 | %-98.7 | -1.68 | %-43.9 | 26 | haber yok |
| ENKAI | %14.0 | %14.0 | %199.6 | %-74.8 | -1.18 | %-26.8 | 24 | temel yok; haber yok; sektör yok |
| GUBRF | %100.0 | %100.0 | %198.3 | %11.2 | -0.12 | %-28.9 | 19 | temel yok; haber yok; sektör yok |
| ENJSA | %61.6 | %36.2 | %182.4 | %-27.2 | -0.62 | %-17.5 | 17 | temel yok; haber yok |
| AKSEN | %106.4 | %44.9 | %173.7 | %17.6 | -0.13 | %-21.3 | 20 | temel yok; haber yok |
| TURSG | %17.7 | %17.7 | %166.8 | %-71.1 | -1.07 | %-28.0 | 21 | temel yok; haber yok; sektör yok |
| TRALT | %-50.0 | %-50.0 | %163.4 | %-138.8 | -1.75 | %-59.5 | 28 | temel yok; haber yok; sektör yok |
| TTKOM | %-40.6 | %-58.4 | %121.8 | %-129.4 | -2.30 | %-54.4 | 22 | temel yok; haber yok |
| AKBNK | %-3.2 | %-3.2 | %117.2 | %-92.0 | -1.20 | %-37.9 | 20 | temel yok; haber yok; sektör yok |
| EREGL | %27.2 | %6.4 | %91.1 | %-61.6 | -0.97 | %-27.4 | 18 | temel yok; haber yok |
| TCELL | %-5.6 | %-13.2 | %86.0 | %-94.4 | -1.87 | %-40.7 | 20 | temel yok; haber yok |
| KRDMD | %-26.9 | %-23.7 | %84.5 | %-115.6 | -1.72 | %-53.9 | 26 | temel yok; haber yok |
| KCHOL | %20.0 | %20.0 | %77.0 | %-68.8 | -1.23 | %-22.2 | 21 | temel yok; haber yok; sektör yok |
| CCOLA | %25.6 | %25.6 | %74.1 | %-63.2 | -1.10 | %-27.5 | 20 | temel yok; haber yok; sektör yok |
| ECILC | %58.7 | %58.7 | %74.0 | %-30.1 | -0.41 | %-28.3 | 14 | temel yok; haber yok; sektör yok |
| MGROS | %36.5 | %16.2 | %67.0 | %-52.3 | -1.02 | %-22.6 | 24 | temel yok; haber yok |
| TOASO | %-6.2 | %12.8 | %63.9 | %-95.0 | -1.49 | %-25.7 | 19 | temel yok; haber yok |
| OYAKC | %59.3 | %59.3 | %57.1 | %-29.5 | -0.64 | %-23.7 | 15 | temel yok; haber yok; sektör yok |
| ISMEN | %1.5 | %1.5 | %43.1 | %-87.3 | -1.49 | %-25.8 | 18 | temel yok; haber yok; sektör yok |
| MAVI | %45.2 | %34.0 | %37.3 | %-43.6 | -0.86 | %-19.4 | 16 | haber yok; sektör yok |
| PETKM | %-44.2 | %-44.2 | %33.7 | %-133.0 | -2.15 | %-52.7 | 20 | temel yok; haber yok; sektör yok |
| THYAO | %9.9 | %10.6 | %29.6 | %-78.9 | -1.69 | %-29.2 | 15 | haber yok |
| FROTO | %-4.7 | %6.3 | %26.2 | %-93.5 | -1.74 | %-31.9 | 19 | haber yok |
| PGSUS | %-36.8 | %-33.7 | %11.9 | %-125.6 | -2.50 | %-56.9 | 19 | temel yok; haber yok |
| ARCLK | %11.3 | %11.3 | %-26.1 | %-77.5 | -1.58 | %-23.1 | 13 | temel yok; haber yok; sektör yok |
| SASA | %9.2 | %9.2 | %-39.2 | %-79.5 | -0.88 | %-29.1 | 14 | temel yok; haber yok; sektör yok |

**Okuma:** ASELS tek başına A'nın en iyi sonucunu (%294,9) veriyor, ama al-tut %752,2: strateji nakitte bekleyip yükselişin büyük kısmını kaçırıyor. Yüksek getirili hisselerde (EKGYO, MPARK, BIMAS, ENKAI) strateji ya zararda ya da al-tut'un çok altında. Hiçbir hissede 10'dan az işlem yok (anekdot uyarısı çıkmadı).

## 5. Eksikler ve dürüst sınırlamalar

- **Sektör benchmark'ı kısmen var.** `src/backtest/sector_benchmark.py` sektördeki diğer hisselerin eşit ağırlıklı günlük getirisinden bir sepet kurar ve `Sector_Benchmark_Return` ile `Alpha_vs_Sector` verir (`run_backtest` aracı ve harness). Sektör etiketinin ilk kelimesi gruplama anahtarıdır ("Retail Trade" ve "Retail / Apparel" tek perakende grubudur); bu, ders çalışması için bir yaklaşımdır. Evrende 30 hissenin 17'sinde en az bir akran vardır (perakende, havayolu, çelik, telekom, kimya, otomotiv, sağlık, elektrik). Diğerleri için çıktı `unavailable` der, sayı uydurmaz. Varyant tablosu için `reports/evidence/strategy_variants_sector.csv` aynı 150 satırı sektör alfasıyla verir (`Sector_Benchmark_Return`, `Alpha_vs_Sector`, `oos_Alpha_vs_Sector`; `python scripts/run_strategy_variants.py reports/evidence/strategy_variants_sector.csv`). Akranı olan 17 hissede (85 satır) medyan sektör alfası A–E varyantlarında −85 ile −103 puan arasındadır ve 85 (hisse, varyant) çiftinin 5'i sektör sepetini geçmiştir. Sektör sepeti 2024-2026'da güçlü yükselen akranların al-tut getirisidir; Supertrend uzun/nakit stratejisi onların gerisinde kalır. İki dosya da aynı düzeltilmiş veriden (30.11.2026) üretilmiştir. Bu rapordaki ana tablo `strategy_variants.csv`'den okunur.
- **Varyantlar ve eşikler** (5 puan, %8, 5 gün) önceden sabit seçildi, bu çalışmada optimize edilmedi; ama başka eşiklerle denenmediği için sağlamlıkları da bilinmiyor.
- **Hayatta kalma ve dönem yanlılığı:** evren 30 hisselik seçilmiş bir BIST örneği ve 2024–2026 güçlü yükselen bir piyasa; al-tut bu yüzden yüksek.
- **Temel veri** 6 hisse için (KAP raporlarından); **haber** katmanı boş. E sonucu bu yüzden yorumlanamaz, C'ninki yalnızca 6 hisseye dayanır.
- Hisse başına 13–29 işlem var; tek hisse sonuçları anekdottur, medyanlar daha güvenilirdir.
- Eğitsel bir karşılaştırmadır; hiçbir varyant bir işlem önerisi değildir.
