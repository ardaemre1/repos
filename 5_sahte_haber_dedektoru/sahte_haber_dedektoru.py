# sahte haber dedektoru - tfidf + birden fazla model
# naive bayes ve logistic regression cok iyi sonuc verdi
# arda emre karabacak

import pandas as pd
import numpy as np
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline


def temizle(metin):
    if not isinstance(metin, str):
        return ''
    metin = metin.lower()
    metin = re.sub(r'http\S+', ' ', metin)
    metin = re.sub(r'<.*?>', ' ', metin)
    metin = re.sub(r'[^a-z\s]', ' ', metin)
    metin = re.sub(r'\s+', ' ', metin).strip()
    return metin


def veri_olustur():
    # gercek projede kaggle fake news dataset kullanilacak
    gercek = [
        "Scientists discover new species of deep sea fish near Pacific coast",
        "Central bank raises interest rates by quarter point to combat inflation",
        "Tech giant reports strong quarterly earnings beating analyst expectations",
        "Climate summit concludes with new agreement on carbon emission targets",
        "University research finds Mediterranean diet reduces cardiovascular risk",
        "Stock markets close higher amid positive economic data on unemployment",
        "Space agency confirms successful satellite launch for earth observation",
        "New study reveals correlation between sleep quality and cognitive performance",
        "Government announces infrastructure investment plan for road and rail",
        "Medical researchers publish findings on treatment resistant depression",
        "Economic indicators suggest moderate growth trajectory for next quarter",
        "Court rules in favor of environmental agency on emission regulation",
        "Technology companies invest in renewable energy to reduce carbon footprint",
        "Public health officials report vaccination rates reaching target levels",
        "Agricultural scientists develop drought resistant crop for food security",
        "Financial regulators impose new guidelines on cryptocurrency exchanges",
        "Researchers identify genetic markers associated with increased longevity",
        "Municipal government approves zoning laws to increase affordable housing",
        "International trade agreement signed to reduce tariffs on manufacturing",
        "Scientists test new battery technology with improved energy density",
        "Economists predict stable growth for emerging markets despite uncertainty",
        "Educational study shows improvement in literacy rates after curriculum reform",
        "Transportation authority announces expansion of public transit network",
        "Environmental monitoring reveals improvement in air quality across regions",
        "Research hospital reports positive outcomes in cancer immunotherapy trial",
    ]

    sahte = [
        "SHOCKING Scientists PROVE 5G towers are secretly controlling human brain waves",
        "BREAKING Government officials caught hiding cure for cancer since the 1970s",
        "EXPOSED The moon landing was COMPLETELY FAKED in a Hollywood studio insider reveals",
        "URGENT New vaccine contains microchips that track your location send data to corporations",
        "REVEALED Chemtrails from planes are deliberately poisoning water supply to control population",
        "BOMBSHELL Billionaires have already colonized Mars and are hiding it from the public",
        "SHOCKING TRUTH Eating raw garlic every morning completely cures diabetes doctors HATE this",
        "BREAKING Flat earth finally PROVEN by leaked NASA documents suppressed for decades",
        "EXPOSED Hollywood elites drinking blood of children to stay young whistleblower confirms",
        "URGENT WARNING New law will force everyone to implant microchip or face prison sentence",
        "SHOCKING Drinking bleach kills coronavirus instantly mainstream media covering it up",
        "REVEALED Aliens have been living among humans for centuries government confirms in secret files",
        "BOMBSHELL Your smartphone records all conversations and sends them to government agencies",
        "BREAKING Doctor discovers miracle pill that makes you lose thirty pounds in three days",
        "EXPOSED The real cure for all cancers is a herb that pharmaceutical companies banned",
        "SHOCKING Banks are planning to cancel all cash and control your every purchase",
        "URGENT Scientists prove eating chocolate every day prevents all types of heart disease",
        "REVEALED Secret tunnel system beneath cities houses government cloning facilities",
        "BOMBSHELL New study proves vaccines have been causing autism rates to soar for decades",
        "BREAKING Entire country secretly converted to totalitarian government media stayed silent",
        "EXPOSED Water fluoridation is a government plot to reduce intelligence of the population",
        "SHOCKING Miracle berry from Amazon cures all forms of cancer in just one week doctors admit",
        "URGENT New satellites can read text messages through walls and rooftops now",
        "REVEALED Ancient civilization technology proves human history is completely wrong",
        "BOMBSHELL Major pharmaceutical company paid scientists to fake climate change research",
    ]

    metinler = [temizle(m) for m in gercek + sahte]
    etiketler = [1]*len(gercek) + [0]*len(sahte)

    df = pd.DataFrame({'metin': metinler, 'etiket': etiketler})
    return df


def karsilastir(X_egitim, X_test, y_egitim, y_test):
    modeller = {
        'Naive Bayes':        Pipeline([('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))), ('m', MultinomialNB())]),
        'Logistic Regression':Pipeline([('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))), ('m', LogisticRegression(max_iter=1000, random_state=42))]),
        'Passive Aggressive': Pipeline([('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))), ('m', PassiveAggressiveClassifier(max_iter=1000, random_state=42))]),
        'Random Forest':      Pipeline([('tfidf', TfidfVectorizer(max_features=2000)),                    ('m', RandomForestClassifier(n_estimators=50, random_state=42))]),
    }

    sonuclar = {}
    for isim, m in modeller.items():
        m.fit(X_egitim, y_egitim)
        sonuclar[isim] = {'model': m, 'acc': accuracy_score(y_test, m.predict(X_test))}

    return sonuclar


def grafik_kaydet(df, sonuclar, X_test, y_test):
    fig, axlar = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle('Sahte Haber Dedektoru', fontsize=12)

    en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['acc'])
    en_iyi = sonuclar[en_iyi_isim]['model']
    tahmin = en_iyi.predict(X_test)

    cm = confusion_matrix(y_test, tahmin)
    ConfusionMatrixDisplay(cm, display_labels=['Sahte','Gercek']).plot(
        ax=axlar[0], colorbar=False, cmap='RdYlGn'
    )
    axlar[0].set_title('Confusion Matrix')

    isimler = list(sonuclar)
    accler  = [sonuclar[i]['acc'] for i in isimler]
    renkler = ['#2ecc71' if a == max(accler) else '#bdc3c7' for a in accler]
    axlar[1].barh(isimler, accler, color=renkler)
    axlar[1].set_xlim(0.4, 1.1)
    axlar[1].set_title('Model Karsilastirma')
    for i, v in enumerate(accler):
        axlar[1].text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=9)

    df['etiket'].value_counts().plot.pie(
        ax=axlar[2], labels=['Gercek','Sahte'],
        autopct='%1.0f%%', colors=['#2ecc71','#e74c3c']
    )
    axlar[2].set_ylabel('')
    axlar[2].set_title('Veri Dagilimi')

    plt.tight_layout()
    plt.savefig('sahte_haber_sonuclari.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = veri_olustur()
    print(f'{len(df)} haber  gercek:{df.etiket.sum()}  sahte:{(df.etiket==0).sum()}\n')

    X = df['metin']
    y = df['etiket']
    X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    sonuclar = karsilastir(X_egitim, X_test, y_egitim, y_test)

    for isim, s in sorted(sonuclar.items(), key=lambda x: -x[1]['acc']):
        print(f'{isim:25s}  {s["acc"]:.3f}')

    en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['acc'])
    en_iyi = sonuclar[en_iyi_isim]['model']
    print(f'\nen iyi: {en_iyi_isim}\n')
    print(classification_report(y_test, en_iyi.predict(X_test), target_names=['Sahte','Gercek']))

    grafik_kaydet(df, sonuclar, X_test, y_test)
    print('grafik kaydedildi.')

    ornekler = [
        "Federal Reserve announces 0.25 percent interest rate adjustment amid economic data review",
        "SHOCKING Scientists finally PROVE that Earth is hollow and lizard people live inside",
        "New research published in medical journal examines effectiveness of diabetes treatment",
        "BREAKING Government has been putting mind control chemicals in tap water for thirty years",
    ]
    tahminler  = en_iyi.predict([temizle(o) for o in ornekler])
    olasiliklar = en_iyi.predict_proba([temizle(o) for o in ornekler])
    print('\nornekler:')
    for o, t, pr in zip(ornekler, tahminler, olasiliklar):
        print(f'  {"GERCEK" if t else "SAHTE "} %{max(pr)*100:.0f}  {o[:60]}')


if __name__ == '__main__':
    main()
