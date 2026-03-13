# RAG Sistemi — PDF / Doküman Soru-Cevap

## Kurulum

```bash
pip install sentence-transformers faiss-cpu gradio pdfplumber anthropic openai
python rag.py
```

Tarayıcıda `http://localhost:7860` açılır.

## API Key Nereden Alınır?

| Sağlayıcı | Link | Ücretsiz Kredi |
|-----------|------|----------------|
| Anthropic | https://console.anthropic.com | $5 başlangıç |
| OpenAI    | https://platform.openai.com   | $5 başlangıç |

Arayüzdeki **API Key** kutusuna yapıştır, hazır.

## API Key Olmadan Çalışır mı?

Evet. Key girilmezse sistem en ilgili döküman parçalarını direkt gösteriyor.  
LLM cevabı üretilmiyor ama hangi bölümün alakalı olduğu görülüyor.

## Mimari

```
Doküman (PDF / TXT)
       ↓
   Parçalama  ←── örtüşen pencereler (overlap), bilgi kaybı yok
       ↓
   Embedding  ←── sentence-transformers (all-MiniLM-L6-v2)
       ↓
  FAISS İndeksi  ←── cosine benzerliği ile hızlı arama
       ↓
Soru → Embedding → En Benzer Parçalar → LLM → Cevap
```

Sentence-transformers veya FAISS eksikse sistem otomatik olarak
TF-IDF + cosine benzerliği moduna geçiyor.

## Kullanılan Kavramlar

**RAG:** Modeli yeniden eğitmek yerine dokümanı anlık sorgulayarak
cevap üretme mimarisi. ChatGPT'nin "kendi dosyalarınla konuşun" özelliğinin temelidir.

**Sentence Transformers:** Metni anlamsal vektöre çeviren model.
`all-MiniLM-L6-v2` — hafif, hızlı, çok dilli destekler.

**FAISS:** Meta'nın vektör arama kütüphanesi. Cosine benzerliğiyle
milyonlarca vektörde milisaniyeler içinde en yakını buluyor.

**Chunking (Parçalama):** Örtüşen (overlapping) pencerelerle bölme.
Parça sınırlarında bilgi kaybı olmuyor.

**TF-IDF Fallback:** Embedding kütüphanesi yoksa anahtar kelime
tabanlı benzerlik hesabıyla çalışmaya devam ediyor.
