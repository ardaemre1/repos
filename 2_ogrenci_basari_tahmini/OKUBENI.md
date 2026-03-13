# 🎓 Proje 2: Öğrenci Başarı Tahmini

**Geliştirici:** Arda Emre Karabacak
**Kullanılan Araçlar:** Python · scikit-learn · pandas · matplotlib
**Konu:** Sınıflandırma · Ensemble Öğrenmesi

---

## Proje Ne Yapıyor?

Bir öğrencinin günlük çalışma saati, derse devam oranı, uyku düzeni, stres seviyesi gibi bilgilere bakarak **sınavı geçip geçemeyeceğini tahmin ediyor.** Eğitim kurumlarında "hangi öğrenci risk altında?" sorusuna erken cevap vermek için kullanılabilir.

**Örnek:**
- Günde 8 saat çalışıyor, %90 devam, önceki not 75 → ✅ GEÇTİ (%99.8)

---

## Kullanılan Özellikler (Giriş Verileri)

| Özellik | Ne Anlama Geliyor |
|---------|-------------------|
| study_hours | Günlük çalışma süresi |
| attendance_rate | Derse katılım yüzdesi |
| prev_grade | Önceki dönem notu |
| sleep_hours | Günlük uyku süresi |
| stress_level | Stres düzeyi (1-10) |
| part_time_job | Yarı zamanlı iş var mı? |
| extracurricular | Kulüp / aktiviteye katılıyor mu? |
| internet_access | İnternet erişimi var mı? |
| family_support | Aile desteği (1-5) |

---

## Kullanılan Yöntemler

**Random Forest:** Yüzlerce karar ağacını aynı anda çalıştırır ve hepsinin kararlarını birleştirir. Tek bir ağaçtan çok daha güvenilirdir — "toplu karar" prensibi çalışır.

**Gradient Boosting:** Ağaçları sırayla eğitir, her yeni ağaç bir öncekinin hatalarını düzeltmeye odaklanır. Adım adım iyileşerek çok güçlü bir model oluşturur.

**Logistic Regression:** Basit ama etkili. Tüm özellikleri bir formüle koyarak olasılık hesaplar. Bu projede en iyi sonucu verdi (%85).

**ROC Eğrisi & AUC:** Modelin "gerçek pozitifleri" ne kadar iyi yakaladığını gösterir. AUC=1 mükemmel, AUC=0.5 rastgele tahmin demek.

**Feature Importance:** Her özelliğin kararı ne kadar etkilediğini gösterir. "Çalışma saati mi daha önemli, stres mi?" sorusunu cevaplar.

---

## Dosyalar

```
2_ogrenci_basari_tahmini/
├── ogrenci_basari_tahmini.py      → Tüm model kodu
├── ogrenci_basari_sonuclari.png   → 4 grafik çıktısı
└── OKUBENI.md                     → Bu dosya
```

---

## Çalıştırmak İçin

```bash
pip install scikit-learn pandas matplotlib numpy
python ogrenci_basari_tahmini.py
```

---

## Sonraki Adımlar (Büyütme Planı)

- UCI Student Performance gerçek verisiyle yeniden eğitim
- SHAP değerleri ile "neden kaldı?" açıklaması
- Streamlit ile interaktif tahmin arayüzü
- Öğrenci bazlı uyarı ve öneri sistemi
