# ogrenci basari tahmini
# 4 model karsilastirdim, logistic regression en iyi cikti
# arda emre karabacak

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline


def veri_uret(n=300, seed=42):
    # gercek projede UCI student performance kullanilacak
    np.random.seed(seed)

    calisma    = np.random.normal(5, 2, n).clip(0, 12)
    devam      = np.random.normal(75, 15, n).clip(0, 100)
    onceki_not = np.random.normal(65, 15, n).clip(0, 100)
    uyku       = np.random.normal(7, 1.5, n).clip(3, 12)
    stres      = np.random.randint(1, 11, n)
    yari_is    = np.random.choice([0, 1], n, p=[0.6, 0.4])
    aktivite   = np.random.choice([0, 1], n, p=[0.5, 0.5])
    internet   = np.random.choice([0, 1], n, p=[0.2, 0.8])
    aile       = np.random.randint(1, 6, n)

    skor = (
        calisma    * 3.5 +
        devam      * 0.4 +
        onceki_not * 0.3 +
        uyku       * 1.5 -
        stres      * 1.2 -
        yari_is    * 5.0 +
        aktivite   * 3.0 +
        internet   * 4.0 +
        aile       * 2.0 +
        np.random.normal(0, 8, n)
    )

    gecti = (skor >= np.percentile(skor, 40)).astype(int)

    df = pd.DataFrame({
        'calisma_saati': calisma.round(1),
        'devam_orani':   devam.round(1),
        'onceki_not':    onceki_not.round(1),
        'uyku_saati':    uyku.round(1),
        'stres':         stres,
        'yari_zamanli':  yari_is,
        'aktivite':      aktivite,
        'internet':      internet,
        'aile_destegi':  aile,
        'gecti':         gecti
    })
    return df


def karsilastir(X_egitim, X_test, y_egitim, y_test):
    modeller = {
        'Logistic Regression': Pipeline([('s', StandardScaler()), ('m', LogisticRegression(max_iter=1000, random_state=42))]),
        'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    sonuclar = {}
    for isim, m in modeller.items():
        m.fit(X_egitim, y_egitim)
        sonuclar[isim] = {'model': m, 'acc': accuracy_score(y_test, m.predict(X_test))}

    return sonuclar


def grafik_kaydet(df, sonuclar, X_test, y_test, kolonlar):
    fig, axlar = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Ogrenci Basari Tahmini', fontsize=12)

    # model karsilastirma
    isimler = list(sonuclar)
    accler  = [sonuclar[i]['acc'] for i in isimler]
    renkler = ['#2ecc71' if a == max(accler) else '#bdc3c7' for a in accler]
    axlar[0, 0].barh(isimler, accler, color=renkler)
    axlar[0, 0].set_xlim(0.5, 1.0)
    axlar[0, 0].set_title('Model Karsilastirma')
    for i, v in enumerate(accler):
        axlar[0, 0].text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=9)

    # feature importance - rf den
    rf = sonuclar['Random Forest']['model']
    onem = pd.Series(rf.feature_importances_, index=kolonlar).sort_values()
    onem.plot.barh(ax=axlar[0, 1], color='steelblue', alpha=0.8)
    axlar[0, 1].set_title('Ozellik Onemleri (RF)')

    # roc
    en_iyi = max(sonuclar, key=lambda x: sonuclar[x]['acc'])
    m = sonuclar[en_iyi]['model']
    prob = m.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    axlar[1, 0].plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC={auc:.2f}')
    axlar[1, 0].plot([0,1],[0,1],'k--', lw=1)
    axlar[1, 0].set_title('ROC Egrisi')
    axlar[1, 0].legend()

    # dagilim
    df['gecti'].value_counts().plot.pie(
        ax=axlar[1, 1], labels=['Kaldi','Gecti'],
        autopct='%1.0f%%', colors=['#e74c3c','#2ecc71']
    )
    axlar[1, 1].set_ylabel('')
    axlar[1, 1].set_title('Gecti / Kaldi')

    plt.tight_layout()
    plt.savefig('ogrenci_basari_sonuclari.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = veri_uret(300)
    print(f'{len(df)} ogrenci  gecti:{df.gecti.sum()}  kaldi:{(df.gecti==0).sum()}\n')

    kolonlar = [c for c in df.columns if c != 'gecti']
    X = df[kolonlar]
    y = df['gecti']

    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sonuclar = karsilastir(X_egitim, X_test, y_egitim, y_test)

    for isim, s in sorted(sonuclar.items(), key=lambda x: -x[1]['acc']):
        print(f'{isim:25s}  {s["acc"]:.3f}')

    en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['acc'])
    en_iyi = sonuclar[en_iyi_isim]['model']
    print(f'\nen iyi: {en_iyi_isim}\n')
    print(classification_report(y_test, en_iyi.predict(X_test), target_names=['Kaldi','Gecti']))

    grafik_kaydet(df, sonuclar, X_test, y_test, kolonlar)
    print('grafik kaydedildi.')

    # ornek bir ogrenci
    ornek = pd.DataFrame([{
        'calisma_saati': 8, 'devam_orani': 90, 'onceki_not': 75,
        'uyku_saati': 7, 'stres': 4, 'yari_zamanli': 0,
        'aktivite': 1, 'internet': 1, 'aile_destegi': 4
    }])
    t = en_iyi.predict(ornek)[0]
    p = en_iyi.predict_proba(ornek)[0]
    print(f'\nornek tahmin: {"GECTI" if t else "KALDI"}  %{max(p)*100:.1f}')


if __name__ == '__main__':
    main()
