# 🎭 Proje 1: Duygu Analizi

**Geliştirici:** Arda Emre Karabacak
**Kullanılan Araçlar:** Python · scikit-learn · pandas · matplotlib
**Konu:** NLP · Metin Sınıflandırma

---

## Proje Ne Yapıyor?

Bir metin verildiğinde (ürün yorumu, tweet, değerlendirme vb.) bunun **olumlu mu yoksa olumsuz mu** olduğunu otomatik olarak söyleyen bir model. Yüzde kaç emin olduğunu da raporluyor.

**Örnek:**
- `"This is an incredible product!"` → ✅ POZİTİF (%97)
- `"Terrible quality, very disappointed."` → ❌ NEGATİF (%96)
- `"Mükemmel bir deneyimdi!"` → ✅ POZİTİF (%94)

---

## Kullanılan Yöntemler

**TF-IDF Vektörleştirme:** Metni sayıya dönüştürür. Bir kelimenin o metinde ne sıklıkla geçtiğine ama genel olarak ne kadar yaygın olduğuna bakarak her kelimeye bir ağırlık verir. "Amazing" kelimesi sadece bu yorumda geçiyorsa önemli, her yerde geçiyorsa önemsiz sayılır.

**Bigram (n-gram):** Tek kelimeler yerine ikili kelime gruplarını da özellik olarak kullanır. "not good" gibi ifadelerde "not" ve "good" ayrı ayrı değil, birlikte anlam taşır.

**Logistic Regression:** İki sınıf arasında (olumlu/olumsuz) karar veren temel sınıflandırma algoritması. Girdi ağırlıklarını öğrenerek olasılık üretir.

**5-Fold Cross Validation:** Veriyi 5 parçaya böler, her seferinde 4'ünde eğitip 1'inde test eder. 5 kez tekrarlar ve ortalamasını alır — böylece modelin gerçek performansını daha güvenilir ölçer.

---

## Dosyalar

```
1_duygu_analizi/
├── duygu_analizi.py             → Tüm model kodu
├── duygu_analizi_sonuclari.png  → Confusion matrix + grafikler
└── OKUBENI.md                   → Bu dosya
```

---

## Çalıştırmak İçin

```bash
pip install scikit-learn pandas matplotlib numpy
python duygu_analizi.py
```

---

## Sonraki Adımlar (Büyütme Planı)

- Twitter API ile gerçek zamanlı yorum analizi
- BERT modeline geçiş (çok daha güçlü NLP)
- Türkçe özelleştirilmiş model
- Flask ile web arayüzü
