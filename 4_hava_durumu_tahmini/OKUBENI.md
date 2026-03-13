# 🌤️ Proje 4: Hava Durumu Sıcaklık Tahmini

**Geliştirici:** Arda Emre Karabacak
**Kullanılan Araçlar:** Python · scikit-learn · pandas · matplotlib
**Konu:** Regresyon · Ensemble Modeller

---

## Proje Ne Yapıyor?

Nem, atmosfer basıncı, rüzgar hızı, bulut örtüsü, UV indeksi gibi meteorolojik ölçümlerden **havanın kaç derece olacağını tahmin ediyor.** 5 farklı regresyon modeli karşılaştırılmış, en iyi sonucu Gradient Boosting vermiş (R²: 0.955, ortalama hata: 1.5°C).

**Örnek:**
- 19 Temmuz, 14:00, Nem:%55, Rüzgar:12km/h, Bulut:%20 → **~27°C tahmin**

---

## Kullanılan Giriş Verileri

| Özellik | Birim | Etkisi |
|---------|-------|--------|
| day_of_year | 1-365 | Mevsimsel sıcaklık |
| hour_of_day | 0-23 | Günlük sıcaklık değişimi |
| humidity | % | Yüksekse sıcaklık düşer |
| pressure | hPa | Yüksek basınç = açık hava |
| wind_speed | km/h | Yüksekse soğutur |
| cloud_cover | % | Yüksekse güneşi keser |
| uv_index | 0-11 | Güneş radyasyonu |

---

## Kullanılan Yöntemler

**Linear Regression (Doğrusal Regresyon):** En basit regresyon. Girdi ile çıktı arasında düz bir çizgi (veya düzlem) çizer. Formül: `sıcaklık = a×nem + b×basınç + c×rüzgar + ...` Katsayıları (a, b, c) veriden öğrenir.

**Ridge Regression:** Linear Regression'ın katsayıların çok büyümesini engelleyen versiyonu. Aşırı öğrenmeye (overfitting) karşı koruma sağlar. Alpha parametresi bu cezanın şiddetini ayarlar.

**Lasso Regression:** Ridge'e benzer ama bazı özelliklerin katsayısını tamamen 0 yapar — yani gereksiz değişkenleri otomatik olarak eliyor.

**Gradient Boosting Regressor:** Zayıf ağaçları sırayla birleştirir. Her yeni ağaç bir önceki modelin hatalarını hedef alır. Adım adım iyileşme → çok güçlü sonuç (R²=0.955).

**R² (R-Kare) Skoru:** Modelin varyansı ne kadar açıkladığını gösterir. R²=1 mükemmel, R²=0 hiçbir şey öğrenmemiş demek. 0.955 → sıcaklığın %95.5'ini açıklıyor.

**MAE (Ortalama Mutlak Hata):** Tahminlerin gerçek değerden ortalama ne kadar saptığı. 1.5°C aldık → oldukça iyi.

---

## Dosyalar

```
4_hava_durumu_tahmini/
├── hava_durumu_tahmini.py       → Tüm model kodu
├── hava_durumu_sonuclari.png    → 4 grafik çıktısı
└── OKUBENI.md                   → Bu dosya
```

---

## Çalıştırmak İçin

```bash
pip install scikit-learn pandas matplotlib numpy
python hava_durumu_tahmini.py
```

---

## Sonraki Adımlar (Büyütme Planı)

- Open-Meteo API ile gerçek İstanbul verisi çekimi (ücretsiz)
- LSTM sinir ağı ile zaman serisi tahmini
- 7 günlük öngörü sistemi
- Streamlit ile interaktif hava dashboard'u
