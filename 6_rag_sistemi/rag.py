# pdf / dokuman soru-cevap sistemi - rag mimarisi
# sentence-transformers + faiss + anthropic veya openai api
# arda emre karabacak

import os
import re
import pickle
import numpy as np

# ---------- opsiyonel kutuphaneler ----------
try:
    import pdfplumber
    PDF_DESTEKLI = True
except ImportError:
    PDF_DESTEKLI = False

try:
    from sentence_transformers import SentenceTransformer
    ST_DESTEKLI = True
except ImportError:
    ST_DESTEKLI = False

try:
    import faiss
    FAISS_DESTEKLI = True
except ImportError:
    FAISS_DESTEKLI = False

try:
    import anthropic
    ANTHROPIC_DESTEKLI = True
except ImportError:
    ANTHROPIC_DESTEKLI = False

try:
    from openai import OpenAI
    OPENAI_DESTEKLI = True
except ImportError:
    OPENAI_DESTEKLI = False

try:
    import gradio as gr
    GRADIO_DESTEKLI = True
except ImportError:
    GRADIO_DESTEKLI = False


# ============================================================
# YARDIMCI FONKSIYONLAR
# ============================================================

def metin_yukle(dosya_yolu: str) -> str:
    uzanti = os.path.splitext(dosya_yolu)[1].lower()

    if uzanti == '.pdf':
        if not PDF_DESTEKLI:
            raise ImportError('pdfplumber eksik. Kur: pip install pdfplumber')
        with pdfplumber.open(dosya_yolu) as pdf:
            sayfalar = []
            for i, sayfa in enumerate(pdf.pages):
                metin = sayfa.extract_text()
                if metin:
                    sayfalar.append(metin)
        if not sayfalar:
            raise ValueError('PDF den metin cikarilamadi. Taramali (scanned) PDF olabilir.')
        return '\n\n'.join(sayfalar)

    elif uzanti == '.txt':
        for enc in ['utf-8', 'latin-1', 'cp1254']:
            try:
                with open(dosya_yolu, 'r', encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise ValueError('Dosya encoding tespit edilemedi.')

    else:
        raise ValueError(f'Desteklenmeyen format: {uzanti}. Sadece .pdf ve .txt kabul ediliyor.')


def parcala(metin: str, parca_boyutu: int = 500, cakisma: int = 100) -> list:
    # once paragraf bolumlere ayir
    paragraflar = re.split(r'\n\s*\n', metin.strip())
    cumleler = []
    for p in paragraflar:
        parcalar_gecici = re.split(r'(?<=[.!?])\s+', p.strip())
        cumleler.extend([c.strip() for c in parcalar_gecici if c.strip()])

    sonuc = []
    mevcut = ''

    for cumle in cumleler:
        if len(mevcut) + len(cumle) + 1 <= parca_boyutu:
            mevcut = (mevcut + ' ' + cumle).strip()
        else:
            if len(mevcut) > 20:
                sonuc.append(mevcut)
            # cakisma: son N karakter sonraki parcaya tasiniyor
            son_kisim = mevcut[-cakisma:] if len(mevcut) > cakisma else mevcut
            mevcut = (son_kisim + ' ' + cumle).strip()

    if len(mevcut) > 20:
        sonuc.append(mevcut)

    # minimum uzunluk filtresi - cok kisa parçalari at ama 20 karakterden az olanlar disinda
    sonuc = [p for p in sonuc if len(p) > 20]

    # hic parca olusmazsa tum metni tek parca olarak kullan
    if not sonuc and metin.strip():
        sonuc = [metin.strip()]

    return sonuc


def tfidf_benzerlik(sorgu: str, parcalar: list, top_k: int = 4) -> list:
    # sentence-transformers yoksa tfidf ile fallback
    if not parcalar:
        return []

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    tum_metinler = [sorgu] + parcalar
    vektorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
    try:
        matris = vektorizer.fit_transform(tum_metinler)
    except ValueError:
        return [{'parca': parcalar[0], 'skor': 0.0, 'idx': 0}]

    if matris.shape[0] < 2:
        return [{'parca': parcalar[0], 'skor': 0.0, 'idx': 0}]

    skorlar = cosine_similarity(matris[0:1], matris[1:])[0]
    en_iyi = np.argsort(skorlar)[::-1][:top_k]

    return [
        {'parca': parcalar[i], 'skor': float(skorlar[i]), 'idx': i}
        for i in en_iyi
        if skorlar[i] > 0.01
    ]


# ============================================================
# API ENTEGRASYONU
# ============================================================

def llm_cevap_uret(soru: str, baglamlar: list, api_saglayici: str, api_key: str) -> str:
    birlesik_baglam = '\n\n---\n\n'.join(
        [f'Parca {i+1}:\n{b}' for i, b in enumerate(baglamlar)]
    )

    sistem = (
        'Sen bir dokuman asistanisin. '
        'Kullanicinin sorularini SADECE asagida verilen dokuman parcalarina dayanarak cevapla. '
        'Dokumanda olmayan bilgileri uydurmа. '
        'Cevaplarini Turkce ver. '
        'Bilgi yoksa "Bu bilgi dokumanда bulunamadi." de.'
    )

    kullanici = (
        f'Asagidaki dokuman parcalarini kullanarak soruyu cevapla.\n\n'
        f'DOKUMAN PARÇALARI:\n{birlesik_baglam}\n\n'
        f'SORU: {soru}'
    )

    if api_saglayici == 'anthropic':
        if not ANTHROPIC_DESTEKLI:
            raise ImportError('anthropic kutuphanesi eksik: pip install anthropic')
        istemci = anthropic.Anthropic(api_key=api_key)
        yanit = istemci.messages.create(
            model='claude-opus-4-5',
            max_tokens=1024,
            system=sistem,
            messages=[{'role': 'user', 'content': kullanici}]
        )
        return yanit.content[0].text

    elif api_saglayici == 'openai':
        if not OPENAI_DESTEKLI:
            raise ImportError('openai kutuphanesi eksik: pip install openai')
        istemci = OpenAI(api_key=api_key)
        yanit = istemci.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': sistem},
                {'role': 'user', 'content': kullanici}
            ],
            max_tokens=1024
        )
        return yanit.choices[0].message.content

    else:
        raise ValueError(f'Bilinmeyen saglayici: {api_saglayici}')


# ============================================================
# ANA RAG SINIFI
# ============================================================

class RAGSistemi:
    def __init__(self):
        self.parcalar = []
        self.dosya_adi = ''
        self.indeks = None        # faiss indeksi
        self.vektorler = None     # numpy array (faiss yoksa kullanilir)
        self.model = None         # sentence transformer

        # sentence-transformers varsa yukle
        if ST_DESTEKLI:
            print('Embedding modeli yukleniyor (ilk seferde biraz surebilir)...')
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            print('Embedding modeli hazir.')
        else:
            print('sentence-transformers bulunamadi, TF-IDF modu aktif.')

    def dokuman_yukle(self, dosya_yolu: str) -> str:
        metin = metin_yukle(dosya_yolu)
        self.parcalar = parcala(metin)
        self.dosya_adi = os.path.basename(dosya_yolu)
        self.indeks = None
        self.vektorler = None

        if not self.parcalar:
            raise ValueError('Dokumandan parca olusturulamadi.')

        # embedding varsa vektore cevir
        if self.model is not None:
            print(f'{len(self.parcalar)} parca icin embedding hesaplaniyor...')
            vek = self.model.encode(self.parcalar, show_progress_bar=False)
            vek = vek.astype('float32')

            if FAISS_DESTEKLI:
                faiss.normalize_L2(vek)
                self.indeks = faiss.IndexFlatIP(vek.shape[1])
                self.indeks.add(vek)
            else:
                # faiss yoksa numpy'da saklayip cosine hesaplanir
                normlar = np.linalg.norm(vek, axis=1, keepdims=True)
                self.vektorler = vek / (normlar + 1e-9)

        ozet = (
            f'{self.dosya_adi} yuklendi.\n'
            f'{len(self.parcalar)} parca, {len(metin):,} karakter\n'
            f'Arama modu: {"FAISS + Embedding" if self.indeks else "Embedding + Numpy" if self.vektorler is not None else "TF-IDF"}'
        )
        print(ozet)
        return ozet

    def _ara(self, soru: str, k: int = 4) -> list:
        if not self.parcalar:
            return []

        # 1) FAISS ile arama
        if self.indeks is not None and self.model is not None:
            sorgu = self.model.encode([soru]).astype('float32')
            faiss.normalize_L2(sorgu)
            skorlar, idxler = self.indeks.search(sorgu, k)
            return [
                {'parca': self.parcalar[idx], 'skor': float(skor), 'idx': int(idx)}
                for skor, idx in zip(skorlar[0], idxler[0])
                if idx >= 0 and skor > 0.15
            ]

        # 2) Numpy cosine (faiss olmadan)
        if self.vektorler is not None and self.model is not None:
            sorgu = self.model.encode([soru]).astype('float32')
            sorgu_norm = sorgu / (np.linalg.norm(sorgu) + 1e-9)
            skorlar = self.vektorler @ sorgu_norm.T
            skorlar = skorlar.flatten()
            en_iyi = np.argsort(skorlar)[::-1][:k]
            return [
                {'parca': self.parcalar[i], 'skor': float(skorlar[i]), 'idx': int(i)}
                for i in en_iyi if skorlar[i] > 0.15
            ]

        # 3) TF-IDF fallback
        return tfidf_benzerlik(soru, self.parcalar, top_k=k)

    def sor(self, soru: str, api_saglayici: str, api_key: str) -> str:
        soru = soru.strip()
        if not soru:
            return 'Lutfen bir soru yazin.'
        if not self.parcalar:
            return 'Once bir dokuman yukleyin.'

        sonuclar = self._ara(soru)
        if not sonuclar:
            return 'Ilgili parca bulunamadi. Farkli kelimelerle tekrar deneyin.'

        baglamlar = [s['parca'] for s in sonuclar]

        # api key girilmemisse direkt parca goster
        if not api_key or not api_key.strip():
            cevap = 'API key girilmedi. En ilgili parcalar:\n\n'
            for i, s in enumerate(sonuclar, 1):
                cevap += f'[{i}] (skor: {s["skor"]:.2f})\n{s["parca"]}\n\n'
            cevap += '---\nLLM cevabi icin yan panelden API key girin.'
            return cevap

        # api cevabi
        try:
            return llm_cevap_uret(soru, baglamlar, api_saglayici, api_key.strip())
        except Exception as e:
            hata = str(e)
            # yaygın hata mesajlarını Türkçeleştir
            if 'Invalid API key' in hata or 'Incorrect API key' in hata or 'authentication' in hata.lower():
                return 'API key gecersiz. Lutfen dogru key girdiginizden emin olun.'
            if 'quota' in hata.lower() or 'rate limit' in hata.lower():
                return 'API limitine ulasildi. Bir sure bekleyip tekrar deneyin.'
            if 'model' in hata.lower() and 'not found' in hata.lower():
                return 'Model bulunamadi. API key ile saglayici eslesmesi yanlis olabilir.'
            return f'API hatasi: {hata}'


# ============================================================
# GRADIO ARAYUZU
# ============================================================

def arayuz_olustur(rag: RAGSistemi):
    def yukle(dosya):
        if dosya is None:
            return 'Dosya secilmedi.'
        try:
            return rag.dokuman_yukle(dosya.name)
        except Exception as e:
            return f'Hata: {e}'

    def soru_sor(soru, gecmis, saglayici, key):
        if not soru.strip():
            return '', gecmis
        cevap = rag.sor(soru, saglayici, key)
        gecmis = gecmis + [(soru, cevap)]
        return '', gecmis

    def temizle():
        return []

    with gr.Blocks(title='RAG Sistemi', theme=gr.themes.Soft()) as demo:
        gr.Markdown('# PDF / TXT Soru-Cevap Sistemi')
        gr.Markdown(
            'Dokuman yukle → API key gir → Soru sor\n\n'
            'API key olmadan da calisiyor: ilgili parcalari direkt gosteriyor.'
        )

        with gr.Row():
            # ---- sol panel ----
            with gr.Column(scale=1, min_width=280):
                gr.Markdown('### 1. Dokuman Yukle')
                dosya_girdi = gr.File(
                    label='PDF veya TXT sec',
                    file_types=['.pdf', '.txt']
                )
                yukle_btn = gr.Button('Yukle ve Indeksle', variant='primary')
                durum = gr.Textbox(
                    label='Durum', interactive=False, lines=4
                )

                gr.Markdown('### 2. API Ayarlari')
                saglayici = gr.Radio(
                    choices=['anthropic', 'openai'],
                    value='anthropic',
                    label='LLM Saglayici'
                )
                api_key = gr.Textbox(
                    label='API Key',
                    placeholder='sk-ant-... veya sk-...',
                    type='password',
                    info='Bos birakilirsa ham parca gosterilir'
                )

                gr.Markdown('---')
                gr.Markdown(
                    '**Nasil calisir?**\n\n'
                    '1. Dokuman parcalara bolunur\n'
                    '2. Parcalar embedding vektorune cevirilir\n'
                    '3. FAISS indeksine kaydedilir\n'
                    '4. Soru gelince en benzer parcalar bulunur\n'
                    '5. LLM bu parcalara bakarak cevap uretir\n\n'
                    '**Kurulum:**\n'
                    '```\npip install sentence-transformers\n'
                    'faiss-cpu gradio pdfplumber\n'
                    'anthropic openai\n```'
                )

            # ---- sag panel ----
            with gr.Column(scale=2):
                gr.Markdown('### 3. Soru Sor')
                sohbet = gr.Chatbot(label='Sohbet', height=460)
                with gr.Row():
                    soru_kutu = gr.Textbox(
                        placeholder='Sorunuzu yazin...',
                        label='',
                        scale=5,
                        container=False
                    )
                    gonder_btn = gr.Button('Gonder', variant='primary', scale=1)
                temizle_btn = gr.Button('Sohbeti Temizle', size='sm')

        # event baglamalari
        yukle_btn.click(yukle, inputs=dosya_girdi, outputs=durum)
        gonder_btn.click(
            soru_sor,
            inputs=[soru_kutu, sohbet, saglayici, api_key],
            outputs=[soru_kutu, sohbet]
        )
        soru_kutu.submit(
            soru_sor,
            inputs=[soru_kutu, sohbet, saglayici, api_key],
            outputs=[soru_kutu, sohbet]
        )
        temizle_btn.click(temizle, outputs=sohbet)

    return demo


# ============================================================
# KOMUT SATIRI MODU (gradio yoksa)
# ============================================================

def cli_modu(rag: RAGSistemi):
    print('\n=== RAG Sistemi - Komut Satiri Modu ===')
    print('Cikis icin: quit\n')

    dosya = input('Dokuman yolu (.pdf veya .txt): ').strip()
    try:
        print(rag.dokuman_yukle(dosya))
    except Exception as e:
        print(f'Hata: {e}')
        return

    saglayici = input('\nAPI saglayici (anthropic/openai): ').strip().lower()
    if saglayici not in ('anthropic', 'openai'):
        saglayici = 'anthropic'
    key = input('API key (bos birakabilirsin): ').strip()

    print('\nHazir. Soru yazabilirsin.\n')
    while True:
        soru = input('Soru: ').strip()
        if soru.lower() in ('quit', 'exit', 'q', 'cikis'):
            break
        if not soru:
            continue
        print('\n' + rag.sor(soru, saglayici, key) + '\n')


# ============================================================
# GIRIS NOKTASI
# ============================================================

if __name__ == '__main__':
    rag = RAGSistemi()

    if GRADIO_DESTEKLI:
        demo = arayuz_olustur(rag)
        print('\nArayuz baslatiliyor...')
        print('Tarayicida ac: http://localhost:7860\n')
        demo.launch(share=False, server_name='0.0.0.0', server_port=7860)
    else:
        print('gradio bulunamadi. Komut satiri modunda devam ediliyor.')
        print('Kurmak icin: pip install gradio\n')
        cli_modu(rag)
