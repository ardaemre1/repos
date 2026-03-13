# duygu analizi - tfidf + logistic regression
# arda emre karabacak

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline


def veri_olustur():
    pozitif = [
        "This product is absolutely amazing and works perfectly",
        "I love this! Best purchase I've ever made",
        "Excellent quality, very happy with my order",
        "Fantastic service and fast delivery",
        "Great value for money, highly recommend",
        "The quality exceeded my expectations",
        "Wonderful experience, will definitely buy again",
        "Very satisfied with this purchase",
        "Outstanding performance, couldn't be happier",
        "Five stars! Exactly what I needed",
        "Really impressed with the build quality",
        "Incredible value, amazing quality product",
        "Absolutely delighted with this purchase",
        "Top quality item, very well made",
        "Great product, works exactly as described",
        "Mukemmel bir urun, cok memnun kaldim",
        "Harika hizmet, kesinlikle tavsiye ederim",
        "Kalite cok iyi, beklentilerimi karsiladi",
        "Super urun, tekrar satin alacagim",
        "Cok begendim, herkese oneririm",
    ]

    negatif = [
        "Terrible product, complete waste of money",
        "Broke after one day, very disappointed",
        "Worst purchase ever, totally useless",
        "Poor quality and the customer service was awful",
        "Do not buy this, it doesn't work at all",
        "Very unhappy with this product",
        "Never buying from this store again",
        "Horrible experience, product arrived damaged",
        "Complete disappointment, nothing as described",
        "Broke immediately, cheap quality junk",
        "Misleading description, very poor product",
        "Awful quality and extremely overpriced",
        "Waste of time and money, deeply regret buying",
        "Really bad product, very poor value",
        "Defective item, total waste of money",
        "Berbat bir urun, param cope gitti",
        "Cok kotu kalite, hic memnun olmadim",
        "Kesinlikle tavsiye etmem, ise yaramiyor",
        "Hayal kirikligi, para israfi",
        "Vasat urun, beklentilerimi karsilamadi",
    ]

    df = pd.DataFrame({
        'metin': pozitif + negatif,
        'etiket': [1]*len(pozitif) + [0]*len(negatif)
    })
    return df


def egit(df):
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        df['metin'], df['etiket'],
        test_size=0.25, random_state=42, stratify=df['etiket']
    )

    boru = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ('lr',    LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ])

    boru.fit(X_egitim, y_egitim)
    tahmin = boru.predict(X_test)
    # cross val daha guvenilir sonuc veriyor tek test bolumunden daha iyi
    cv = cross_val_score(boru, df['metin'], df['etiket'], cv=5)

    return boru, X_test, y_test, tahmin, cv


def grafik_kaydet(y_test, tahmin, cv, df):
    fig, axlar = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle('Duygu Analizi', fontsize=12)

    cm = confusion_matrix(y_test, tahmin)
    ConfusionMatrixDisplay(cm, display_labels=['Negatif', 'Pozitif']).plot(
        ax=axlar[0], colorbar=False, cmap='Blues'
    )
    axlar[0].set_title('Confusion Matrix')

    axlar[1].bar(range(1, 6), cv, color='steelblue', alpha=0.75)
    axlar[1].axhline(cv.mean(), color='tomato', linestyle='--', label=f'ort {cv.mean():.2f}')
    axlar[1].set_title('5-Fold CV')
    axlar[1].set_ylim(0, 1.1)
    axlar[1].legend(fontsize=8)

    df['etiket'].value_counts().plot.pie(
        ax=axlar[2], labels=['Pozitif', 'Negatif'],
        autopct='%1.0f%%', colors=['#2ecc71', '#e74c3c']
    )
    axlar[2].set_ylabel('')
    axlar[2].set_title('Veri Dagilimi')

    plt.tight_layout()
    plt.savefig('duygu_analizi_sonuclari.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = veri_olustur()
    print(f'{len(df)} ornek yuklendi\n')

    model, X_test, y_test, tahmin, cv = egit(df)

    print(f'test acc : {accuracy_score(y_test, tahmin):.3f}')
    print(f'cv ort   : {cv.mean():.3f}  std {cv.std():.3f}')
    print()
    print(classification_report(y_test, tahmin, target_names=['Negatif', 'Pozitif']))

    grafik_kaydet(y_test, tahmin, cv, df)
    print('grafik kaydedildi.')

    # birkac cumle test
    ornekler = [
        "This is an incredible product, I absolutely love it!",
        "Terrible quality, broke after two days.",
        "Mukemmel deneyim, tavsiye ederim!",
        "Cok kotu, param bosa gitti.",
    ]
    tahminler = model.predict(ornekler)
    olasilik  = model.predict_proba(ornekler)
    print('\nornekler:')
    for c, t, o in zip(ornekler, tahminler, olasilik):
        print(f'  {"POZ" if t else "NEG"} %{max(o)*100:.0f}  {c[:50]}')


if __name__ == '__main__':
    main()
