# 🛒 Proje 3: Müşteri Segmentasyonu

**Geliştirici:** Arda Emre Karabacak
**Kullanılan Araçlar:** Python · scikit-learn · pandas · matplotlib
**Konu:** Kümeleme (Clustering) · CRM Analitiği

---

## Proje Ne Yapıyor?

500 müşteriyi alışveriş davranışlarına göre **4 farklı gruba ayırıyor.** Her gruba özel pazarlama stratejisi üretiyor. Herhangi bir "doğru cevap" etiketi olmadan, veriyi kendi kendine gruplayarak anlam çıkarıyor.

**Oluşan Segmentler:**

| Segment | Profil | Strateji |
|---------|--------|----------|
| ⭐ VIP Müşteri | Son satın aldı, çok alıyor, çok para harcıyor | Özel sadakat programı |
| 💚 Sadık Müşteri | Düzenli alıyor, orta harcama | Çapraz satış, puan sistemi |
| 🆕 Yeni Müşteri | Az önce geldi, az alım | Karşılama paketi, ilk indirim |
| 😴 Uyuyan Müşteri | Uzun süredir gelmiyor | "Sizi özledik" kampanyası |

---

## RFM Nedir?

Bu projenin temelini oluşturan pazarlama analiz yöntemi:

- **R (Recency):** Son alışverişten kaç gün geçti? → Az geçtiyse iyi
- **F (Frequency):** Toplam kaç kez alışveriş yaptı? → Çoksa iyi
- **M (Monetary):** Toplamda ne kadar harcadı? → Çoksa iyi

---

## Kullanılan Yöntemler

**K-Means Kümeleme:** Veri noktalarını k adet kümeye ayırır. Her kümenin bir merkezi (centroid) vardır. Her nokta, kendine en yakın merkeze atanır. Merkez güncellenir, tekrar atanır — bu döngü yakınsayana kadar devam eder.

**StandardScaler:** K-Means mesafeye dayalı çalışır. "1000 TL harcama" ile "5 alışveriş sayısı" gibi farklı ölçeklerdeki veriler olduğu gibi kullanılırsa büyük sayılar her şeye hâkim olur. Scaler tüm değerleri aynı ölçeğe getirir.

**Elbow Method:** "Kaç küme kullanalım?" sorusunun cevabı. Her k değeri için toplam hata hesaplanır. Hata azalması yavaşladığı nokta (dirsek) optimum k'dır.

**Silhouette Score:** Kümelemenin kalitesini ölçer (0-1 arası). Her nokta kendi kümesine ne kadar yakın, diğer kümelere ne kadar uzak? 0.59 aldık → iyi bir ayrışma.

---

## Dosyalar

```
3_musteri_segmentasyonu/
├── musteri_segmentasyonu.py          → Tüm model kodu
├── musteri_segmentasyonu_sonuclari.png → 4 grafik çıktısı
└── OKUBENI.md                        → Bu dosya
```

---

## Çalıştırmak İçin

```bash
pip install scikit-learn pandas matplotlib numpy
python musteri_segmentasyonu.py
```

---

## Sonraki Adımlar (Büyütme Planı)

- UCI Online Retail II gerçek verisiyle yeniden analiz
- DBSCAN ile gürültülü veri tespiti
- Power BI / Tableau dashboard entegrasyonu
- Segment bazlı otomatik email şablonu üretimi
