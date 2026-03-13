# musteri segmentasyonu - rfm analizi + kmeans
# arda emre karabacak

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def veri_uret(n=500, seed=42):
    np.random.seed(seed)

    tipler = {
        'vip':    {'r': (5,10),    'f': (30,10), 'm': (5000,1500)},
        'sadik':  {'r': (20,15),   'f': (15,5),  'm': (1500,500)},
        'uyuyan': {'r': (180,60),  'f': (3,2),   'm': (300,150)},
        'yeni':   {'r': (10,5),    'f': (2,1),   'm': (200,100)},
    }

    satirlar = []
    for tip, p in tipler.items():
        k = n // len(tipler)
        r = np.random.normal(p['r'][0], p['r'][1], k).clip(1, 365).round()
        f = np.random.normal(p['f'][0], p['f'][1], k).clip(1, 60).round()
        m = np.random.normal(p['m'][0], p['m'][1], k).clip(10, 20000).round(2)
        for i in range(k):
            satirlar.append({'recency': int(r[i]), 'frequency': int(f[i]), 'monetary': float(m[i])})

    df = pd.DataFrame(satirlar).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def en_iyi_k(X_olcekli):
    inertialar, silhouetteler = [], []
    aralik = range(2, 9)
    for k in aralik:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiket = km.fit_predict(X_olcekli)
        inertialar.append(km.inertia_)
        silhouetteler.append(silhouette_score(X_olcekli, etiket))
    return list(aralik), inertialar, silhouetteler


def segment_ata(df):
    # rfm skoruna gore siralayip isim veriyorum
    ozet = df.groupby('kume')[['recency','frequency','monetary']].mean()
    ozet['genel'] = -ozet['recency']/ozet['recency'].max() + \
                     ozet['frequency']/ozet['frequency'].max() + \
                     ozet['monetary']/ozet['monetary'].max()
    sirali = ozet.sort_values('genel', ascending=False)
    isimler = {
        sirali.index[0]: 'VIP',
        sirali.index[1]: 'Sadik',
        sirali.index[2]: 'Yeni',
        sirali.index[3]: 'Uyuyan',
    }
    df['segment'] = df['kume'].map(isimler)
    return df


def grafik_kaydet(df, aralik, inertialar, silhouetteler):
    renkler = {'VIP': '#f39c12', 'Sadik': '#2ecc71', 'Yeni': '#3498db', 'Uyuyan': '#95a5a6'}

    fig, axlar = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Musteri Segmentasyonu', fontsize=12)

    axlar[0, 0].plot(aralik, inertialar, 'o-', color='steelblue')
    axlar[0, 0].axvline(4, color='tomato', linestyle='--', alpha=0.7, label='k=4')
    axlar[0, 0].set_title('Elbow')
    axlar[0, 0].legend(fontsize=8)

    axlar[0, 1].plot(aralik, silhouetteler, 'o-', color='green')
    axlar[0, 1].axvline(4, color='tomato', linestyle='--', alpha=0.7, label='k=4')
    axlar[0, 1].set_title('Silhouette')
    axlar[0, 1].legend(fontsize=8)

    for seg, renk in renkler.items():
        m = df['segment'] == seg
        axlar[1, 0].scatter(df.loc[m, 'recency'], df.loc[m, 'monetary'],
                            label=seg, c=renk, alpha=0.4, s=20)
    axlar[1, 0].set_xlabel('Recency')
    axlar[1, 0].set_ylabel('Monetary')
    axlar[1, 0].legend(fontsize=8)
    axlar[1, 0].set_title('Recency vs Monetary')

    sayilar = df['segment'].value_counts()
    b = axlar[1, 1].bar(range(len(sayilar)), sayilar.values,
                         color=[renkler[s] for s in sayilar.index])
    axlar[1, 1].set_xticks(range(len(sayilar)))
    axlar[1, 1].set_xticklabels(sayilar.index, rotation=10)
    axlar[1, 1].set_title('Segment Buyuklukleri')
    for bar, v in zip(b, sayilar.values):
        axlar[1, 1].text(bar.get_x() + bar.get_width()/2, v+1, str(v), ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('musteri_segmentasyonu_sonuclari.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = veri_uret(500)
    print(f'{len(df)} musteri yuklendi\n')
    print(df[['recency','frequency','monetary']].describe().round(1))

    olcekleyici = StandardScaler()
    X = olcekleyici.fit_transform(df[['recency','frequency','monetary']])

    aralik, inertialar, silhouetteler = en_iyi_k(X)
    print(f'\nk=4 silhouette: {silhouetteler[2]:.3f}')

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['kume'] = km.fit_predict(X)
    df = segment_ata(df)

    ozet = df.groupby('segment')[['recency','frequency','monetary']].mean().round(1)
    ozet['kisi'] = df.groupby('segment').size()
    print(f'\n{ozet}')

    grafik_kaydet(df, aralik, inertialar, silhouetteler)
    print('\ngrafik kaydedildi.')

    strategiler = {
        'VIP':    'ozel sadakat, erken erisim',
        'Sadik':  'capraz satis, puan sistemi',
        'Yeni':   'karsilama paketi, ilk indirim',
        'Uyuyan': 'win-back kampanyasi, %30 indirim',
    }
    print()
    for seg, s in strategiler.items():
        n = (df['segment'] == seg).sum()
        print(f'{seg} ({n}): {s}')


if __name__ == '__main__':
    main()
