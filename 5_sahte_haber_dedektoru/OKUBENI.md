# 🕵️ Proje 5: Sahte Haber Dedektörü

**Geliştirici:** Arda Emre Karabacak
**Kullanılan Araçlar:** Python · scikit-learn · pandas · matplotlib
**Konu:** NLP · Bilgi Doğrulama · Sosyal Fayda

---

## Proje Ne Yapıyor?

Bir haber metnini okuyarak **gerçek mi yoksa sahte mi olduğunu** tespit ediyor. Metin temizleme → kelime vektörleştirme → sınıflandırma adımlarını içeren tam bir NLP pipeline'ı.

**Örnek:**
- `"Central bank raises interest rates..."` → ✅ GERÇEK (%62)
- `"SHOCKING: Scientists PROVE that 5G towers control brains"` → 🚨 SAHTE (%65)

---

## Sahte Haberlerin Dil Özellikleri

Modelin öğrendiği örüntüler:

| Gerçek Haber | Sahte Haber |
|--------------|-------------|
| Nötr, ölçülü başlık | BÜYÜK HARF, ünlem, sansasyonel |
| "araştırmacılar buldu" | "EXPOSED", "SHOCKING", "BOMBSHELL" |
| Kurumsal kaynak | Anonim "insider", "whistleblower" |
| Spesifik, ölçülebilir iddia | Geniş komplo teorisi |

---

## Kullanılan Yöntemler

**Metin Ön İşleme:** Ham metin doğrudan kullanılamaz. URL'ler, HTML etiketleri, büyük-küçük harf farkları, özel karakterler temizlenir. "Amazing!" ve "amazing" aynı kelimedir, modelin bunu bilmesi gerekir.

**TF-IDF (Term Frequency-Inverse Document Frequency):** Kelimeleri sayıya çevirir. "SHOCKING" sahte haberlerde çok geçiyor, gerçeklerde az → yüksek ayırt edici güç kazanıyor. Yaygın kelimeler ("the", "is") düşük ağırlık alıyor.

**Naive Bayes:** Olasılık teorisine (Bayes Teoremi) dayalı hızlı sınıflandırıcı. "Bu kelimelerin bu birlikteliği gerçek haberlerde mi yoksa sahtede mi daha çok görülür?" sorusunu cevaplar. NLP problemlerinde genellikle iyi baseline sağlar.

**Passive Aggressive Classifier:** Doğru tahmin yaptığında değişmez (passive), hatalı tahminde agresif biçimde güncellenir (aggressive). Büyük metin verisinde çok hızlı çalışır.

**Pipeline:** Ön işleme + vektörleştirme + model adımlarını tek bir nesneye bağlar. Yeni veri geldiğinde hepsini sırayla otomatik uygular.

---

## Dosyalar

```
5_sahte_haber_dedektoru/
├── sahte_haber_dedektoru.py    → Tüm model kodu
├── sahte_haber_sonuclari.png   → Confusion matrix + grafikler
└── OKUBENI.md                  → Bu dosya
```

---

## Çalıştırmak İçin

```bash
pip install scikit-learn pandas matplotlib numpy
python sahte_haber_dedektoru.py
```

---

## Sonraki Adımlar (Büyütme Planı)

- Kaggle Fake News Dataset (20.000+ haber) ile yeniden eğitim
- BERT fine-tuning ile çok daha güçlü model
- Türkçe sahte haber tespiti
- Chrome extension olarak tarayıcıya entegrasyon
- Kaynak güvenilirliği skoru entegrasyonu
