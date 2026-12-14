# 🎬 Netflix Filmleri ve Dizileri - Keşifsel Veri Analizi (EDA)

**Veri seti:** Netflix Movies and TV Shows (`netflix_titles.csv`)

Bu notebook'ta Netflix kataloğunu **içerik türü, yıllar, ülkeler, kategoriler, yaş sınırı, süreler ve Türkiye** açısından inceliyoruz. Her analiz hücresinin altında çıkan sonuçların yorumu, en sonda da genel yorumlar yer alıyor.

| | |
|---|---|
| 📂 Notebook dosyası | [`netflix_eda.ipynb`](netflix_eda.ipynb) |
| 🗂️ Veri seti | [Netflix Movies and TV Shows (Kaggle)](https://www.kaggle.com/datasets/shivamb/netflix-shows) |
| 🛠️ Araçlar | Python · pandas · NumPy · Matplotlib · Seaborn |

> Aşağıdaki kodlar Kaggle'da çalıştırılmıştır; çıktılar ve grafikler kodların gerçek çıktısıdır.

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
```

```
/kaggle/input/datasets/shivamb/netflix-shows/netflix_titles.csv
```

```python
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Veri setini okuyalım
df = pd.read_csv('/kaggle/input/datasets/shivamb/netflix-shows/netflix_titles.csv')

print("Satır sayısı:", df.shape[0])
print("Sütun sayısı:", df.shape[1])
print("Sütunlar:", df.columns.tolist())

df.head()
```

```
Satır sayısı: 8807
Sütun sayısı: 12
Sütunlar: ['show_id', 'type', 'title', 'director', 'cast', 'country', 'date_added', 'release_year', 'rating', 'duration', 'listed_in', 'description']
```

|    | show_id   | type    | title                 | director        | cast                                     | country       | date_added         |   release_year | rating   |
|---:|:----------|:--------|:----------------------|:----------------|:-----------------------------------------|:--------------|:-------------------|---------------:|:---------|
|  0 | s1        | Movie   | Dick Johnson Is Dead  | Kirsten Johnson | nan                                      | United States | September 25, 2021 |           2020 | PG-13    |
|  1 | s2        | TV Show | Blood & Water         | nan             | Ama Qamata, Khosi Ngema, Gail Mabalane,  | South Africa  | September 24, 2021 |           2021 | TV-MA    |
|  2 | s3        | TV Show | Ganglands             | Julien Leclercq | Sami Bouajila, Tracy Gotoas, Samuel Jouy | nan           | September 24, 2021 |           2021 | TV-MA    |
|  3 | s4        | TV Show | Jailbirds New Orleans | nan             | nan                                      | nan           | September 24, 2021 |           2021 | TV-MA    |
|  4 | s5        | TV Show | Kota Factory          | nan             | Mayur More, Jitendra Kumar, Ranjan Raj,  | India         | September 24, 2021 |           2021 | TV-MA    |

*(ilk 9 sütun gösteriliyor)*

```python
# Eksik veri kontrolü
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_table = pd.concat([missing_data, missing_percent], axis=1, keys=['Eksik Sayı', 'Eksik Oran (%)'])
print("Eksik Veri Raporu:")
print(missing_table[missing_table['Eksik Sayı'] > 0].sort_values('Eksik Sayı', ascending=False).round(1))
```

```
Eksik Veri Raporu:
            Eksik Sayı  Eksik Oran (%)
director          2634            29.9
country            831             9.4
cast               825             9.4
date_added          10             0.1
rating               4             0.0
duration             3             0.0
```

```python
# Film ve dizi sayıları
tur_sayilari = df['type'].value_counts()
print("İçerik Türü Dağılımı:")
print(tur_sayilari)
print()
print("Oranlar (%):")
print((df['type'].value_counts(normalize=True) * 100).round(1))

# Görselleştirelim
plt.figure(figsize=(6, 4))
sns.barplot(x=tur_sayilari.index, y=tur_sayilari.values, hue=tur_sayilari.index, palette=['#E50914', '#221F1F'], legend=False)
plt.title('Netflix - Film ve Dizi Sayısı')
plt.ylabel('İçerik Sayısı')
plt.xlabel('')
plt.show()
```

```
İçerik Türü Dağılımı:
type
Movie      6131
TV Show    2676
Name: count, dtype: int64

Oranlar (%):
type
Movie      69.6
TV Show    30.4
Name: proportion, dtype: float64
```

![01_film_dizi](images/01_film_dizi.png)

```python
# Süresi boş olan 3 satıra yakından bakalım
print(df[df['duration'].isna()][['title', 'type', 'rating', 'duration']])
```

```
                                     title   type  rating duration
5541                       Louis C.K. 2017  Movie  74 min      NaN
5794                 Louis C.K.: Hilarious  Movie  84 min      NaN
5813  Louis C.K.: Live at the Comedy Store  Movie  66 min      NaN
```

```python
# Veri temizliği
# 1) Kayan süre bilgisini rating sütunundan duration sütununa taşıyalım
hatali = df['duration'].isna() & df['rating'].str.contains('min', na=False)
df.loc[hatali, 'duration'] = df.loc[hatali, 'rating']
df.loc[hatali, 'rating'] = np.nan

# 2) Eklenme tarihini tarih formatına çevirip yılını ayıralım
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), format='mixed')
df['year_added'] = df['date_added'].dt.year

print("Düzeltilen satır sayısı:", hatali.sum())
print("Eklenme yılı aralığı:", int(df['year_added'].min()), "-", int(df['year_added'].max()))
print("Yapım yılı aralığı:", df['release_year'].min(), "-", df['release_year'].max())
```

```
Düzeltilen satır sayısı: 3
Eklenme yılı aralığı: 2008 - 2021
Yapım yılı aralığı: 1925 - 2021
```

**Yorum:** Veri setinde **8.807 içerik** var: **6.131 film (%69,6)** ve **2.676 dizi (%30,4)**. Yani Netflix kataloğunun yaklaşık 10'da 7'si film.
- **Eksik veri:** Yönetmen bilgisinin **%29,9**'u boş. Bunun ana nedeni dizilerde genelde tek bir yönetmen olmaması. Ülke ve oyuncu bilgisi **%9,4** oranında eksik.
- **Veri hatası:** Louis C.K.'nin 3 stand-up gösterisinde süre bilgisi (örn. "74 min") yanlışlıkla yaş sınırı (`rating`) sütununa yazılmış. Bu 3 satırı düzelttik.
- İçerikler Netflix'e **2008-2021** arasında eklenmiş; yapım yılları **1925-2021** aralığında.

```python
# Yıllara göre Netflix'e eklenen içerik sayısı
yillik = df.dropna(subset=['year_added']).groupby(['year_added', 'type']).size().unstack(fill_value=0)
yillik.index = yillik.index.astype(int)
yillik = yillik[yillik.index >= 2015]
print("Yıllara Göre Eklenen İçerik:")
print(yillik)
print()
print("En çok içerik eklenen yıl:", yillik.sum(axis=1).idxmax(), "-", yillik.sum(axis=1).max(), "içerik")

# Görselleştirelim
yillik.plot(kind='bar', figsize=(10, 5), color=['#E50914', '#221F1F'])
plt.title('Yıllara Göre Netflix\'e Eklenen Film ve Dizi Sayısı')
plt.xlabel('Eklenme Yılı')
plt.ylabel('İçerik Sayısı')
plt.xticks(rotation=0)
plt.legend(title='')
plt.show()
```

```
Yıllara Göre Eklenen İçerik:
type        Movie  TV Show
year_added                
2015           56       26
2016          253      176
2017          839      349
2018         1237      412
2019         1424      592
2020         1284      595
2021          993      505

En çok içerik eklenen yıl: 2019 - 2016 içerik
```

![02_yillara_gore](images/02_yillara_gore.png)

**Yorum:** Netflix 2016'dan itibaren kataloğunu hızla büyütmüş: 2015'te 82 olan yıllık yeni içerik, **2019'da 2.016**'ya ulaşmış (zirve yılı).
- 2019'dan sonra **eklenen film sayısı düşmüş** (1.424 → 1.284 → 993), **dizi sayısı ise ~590 civarında sabit** kalmış. Yani yeni içerikler arasında dizilerin payı artıyor (2019'da %29, 2021'de %34).
- **Not:** Veri setindeki en son ekleme Eylül 2021'de; yani 2021 yılı eksik ve 2021'deki düşüşün bir kısmı bundan kaynaklanıyor.

```python
# En çok içerik üreten 10 ülke
# Bir içerikte birden fazla ülke olabilir (örn. "United States, India"), bunları ayıralım
ulkeler = df['country'].dropna().str.split(', ').explode().str.strip()
ulkeler = ulkeler[ulkeler != '']
top_ulke = ulkeler.value_counts().head(10)
print("En Çok İçerik Üreten 10 Ülke:")
print(top_ulke)
print()
print("Toplam farklı ülke sayısı:", ulkeler.nunique())
print("ABD'nin payı (%):", round(top_ulke.iloc[0] / len(ulkeler) * 100, 1))

plt.figure(figsize=(9, 5))
sns.barplot(x=top_ulke.values, y=top_ulke.index, hue=top_ulke.index, palette='Reds_r', legend=False)
plt.title('En Çok İçerik Üreten 10 Ülke')
plt.xlabel('İçerik Sayısı')
plt.ylabel('')
plt.show()
```

```
En Çok İçerik Üreten 10 Ülke:
country
United States     3689
India             1046
United Kingdom     804
Canada             445
France             393
Japan              318
Spain              232
South Korea        231
Germany            226
Mexico             169
Name: count, dtype: int64

Toplam farklı ülke sayısı: 126
ABD'nin payı (%): 36.8
```

![03_ulkeler](images/03_ulkeler.png)

**Yorum:** Katalogda **126 farklı ülkeden** içerik var, ama dağılım çok dengesiz: **ABD (3.689)** tek başına tüm ülke etiketlerinin **%36,8**'ini oluşturuyor. ABD'yi **Hindistan (1.046)** ve **İngiltere (804)** izliyor. Hindistan'ın ikinci sırada olması, Netflix'in büyük nüfuslu pazarlarda yerel içeriğe yatırım yaptığını gösteriyor. Listede **Güney Kore (231)** ve **Japonya (318)** gibi Asya ülkelerinin de olması K-drama ve anime popülerliğiyle uyumlu.

```python
# En popüler 10 tür (listed_in sütunu)
turler = df['listed_in'].str.split(', ').explode().str.strip()
top_tur = turler.value_counts().head(10)
print("En Çok İçerik Olan 10 Tür:")
print(top_tur)
print()
print("Toplam farklı tür sayısı:", turler.nunique())
print("Bir içerikte ortalama tür sayısı:", round(df['listed_in'].str.split(', ').str.len().mean(), 2))

plt.figure(figsize=(9, 5))
sns.barplot(x=top_tur.values, y=top_tur.index, hue=top_tur.index, palette='rocket', legend=False)
plt.title('En Çok İçerik Olan 10 Tür')
plt.xlabel('İçerik Sayısı')
plt.ylabel('')
plt.show()
```

```
En Çok İçerik Olan 10 Tür:
listed_in
International Movies        2752
Dramas                      2427
Comedies                    1674
International TV Shows      1351
Documentaries                869
Action & Adventure           859
TV Dramas                    763
Independent Movies           756
Children & Family Movies     641
Romantic Movies              616
Name: count, dtype: int64

Toplam farklı tür sayısı: 42
Bir içerikte ortalama tür sayısı: 2.19
```

![04_turler](images/04_turler.png)

**Yorum:** Netflix'te **42 farklı tür** var ve bir içerik ortalama **2,19 türe** ekleniyor. En kalabalık kategori **International Movies (2.752)**; yani ABD dışı filmler kataloğun çok büyük bir parçası. Onu **Dramas (2.427)** ve **Comedies (1.674)** izliyor. Dizilerde de en büyük kategori **International TV Shows (1.351)**. Bu, ülke analiziyle birlikte Netflix'in **küresel/yerel içerik stratejisini** açıkça gösteriyor.

```python
# Yaş sınırı (rating) dağılımı
rating_sayilari = df['rating'].value_counts()
print("Yaş Sınırı Dağılımı:")
print(rating_sayilari)
print()
yetiskin = df['rating'].isin(['TV-MA', 'R', 'NC-17']).mean() * 100
print("Yetişkinlere yönelik içerik oranı (TV-MA, R, NC-17) (%):", round(yetiskin, 1))

plt.figure(figsize=(11, 5))
sns.countplot(data=df, x='rating', hue='type', order=rating_sayilari.index, palette=['#E50914', '#221F1F'])
plt.title('Yaş Sınırına Göre Film ve Dizi Sayısı')
plt.xlabel('Yaş Sınırı')
plt.ylabel('İçerik Sayısı')
plt.legend(title='')
plt.show()
```

```
Yaş Sınırı Dağılımı:
rating
TV-MA       3207
TV-14       2160
TV-PG        863
R            799
PG-13        490
TV-Y7        334
TV-Y         307
PG           287
TV-G         220
NR            80
G             41
TV-Y7-FV       6
NC-17          3
UR             3
Name: count, dtype: int64

Yetişkinlere yönelik içerik oranı (TV-MA, R, NC-17) (%): 45.5
```

![05_yas_siniri](images/05_yas_siniri.png)

**Yorum:** En yaygın yaş sınırı **TV-MA (3.207)**, yani sadece yetişkinler için olan içerikler. Onu **TV-14 (2.160)** izliyor. TV-MA, R ve NC-17 birlikte kataloğun **%45,5**'ini oluşturuyor: Netflix'in ana hedef kitlesi açıkça **yetişkinler ve gençler**. Çocuklara yönelik kategorilerde (TV-Y, TV-Y7) dizilerin filmlerden fazla olması dikkat çekiyor; çocuk içeriğinde dizi formatı öne çıkıyor. R, PG-13 gibi sinema derecelendirmeleri ise neredeyse sadece filmlerde var.

```python
# Film süreleri ve dizi sezon sayıları
filmler = df[df['type'] == 'Movie'].copy()
diziler = df[df['type'] == 'TV Show'].copy()
filmler['dakika'] = filmler['duration'].str.replace(' min', '').astype(int)
diziler['sezon'] = diziler['duration'].str.split(' ').str[0].astype(int)

print("Film Süresi İstatistikleri (dakika):")
print(filmler['dakika'].describe().round(1))
print()
print("Dizi Sezon Sayısı Dağılımı (ilk 5):")
print(diziler['sezon'].value_counts().head(5))
print("Tek sezonluk dizi oranı (%):", round((diziler['sezon'] == 1).mean() * 100, 1))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(filmler['dakika'], bins=40, color='#E50914', ax=axes[0])
axes[0].set_title('Film Sürelerinin Dağılımı')
axes[0].set_xlabel('Süre (dakika)')
sezon = diziler['sezon'].value_counts().sort_index().head(8)
sns.barplot(x=sezon.index, y=sezon.values, color='#221F1F', ax=axes[1])
axes[1].set_title('Dizilerin Sezon Sayısı')
axes[1].set_xlabel('Sezon Sayısı')
axes[1].set_ylabel('Dizi Sayısı')
plt.tight_layout()
plt.show()
```

```
Film Süresi İstatistikleri (dakika):
count    6131.0
mean       99.6
std        28.3
min         3.0
25%        87.0
50%        98.0
75%       114.0
max       312.0
Name: dakika, dtype: float64

Dizi Sezon Sayısı Dağılımı (ilk 5):
sezon
1    1793
2     425
3     199
4      95
5      65
Name: count, dtype: int64
Tek sezonluk dizi oranı (%): 67.0
```

![06_sure_sezon](images/06_sure_sezon.png)

**Yorum:**
- **Filmler:** Ortalama süre **99,6 dakika**, medyan **98 dakika**. Filmlerin yarısı **87-114 dakika** arasında; histogram 90-100 dakika civarında tepe yapıyor. En kısa içerik 3 dakika (kısa film), en uzun 312 dakika.
- **Diziler:** Dizilerin **%67'si (1.793) sadece 1 sezonluk**. Sezon sayısı arttıkça dizi sayısı hızla düşüyor (2 sezon: 425, 3 sezon: 199). Bu; mini dizilerin, yeni başlayan yapımların ve ikinci sezonu çekilmeden iptal edilen dizilerin çokluğunu gösteriyor.

```python
# Türkiye içerikleri
tr = df[df['country'].str.contains('Turkey', na=False)]
print("Türkiye'den içerik sayısı:", len(tr))
print("Ülkeler arasındaki sırası:", list(ulkeler.value_counts().index).index('Turkey') + 1)
print()
print("Tür Dağılımı:")
print(tr['type'].value_counts())
print()
print("En çok görülen 5 kategori:")
print(tr['listed_in'].str.split(', ').explode().value_counts().head(5))
print()
print("Netflix'e eklenme yılları:")
print(tr['year_added'].value_counts().sort_index())

plt.figure(figsize=(8, 4))
tr_yil = tr.groupby(['year_added', 'type']).size().unstack(fill_value=0)
tr_yil.index = tr_yil.index.astype(int)
tr_yil.plot(kind='bar', stacked=True, color=['#E50914', '#221F1F'], ax=plt.gca())
plt.title('Türkiye İçeriklerinin Netflix\'e Eklenme Yılları')
plt.xlabel('Eklenme Yılı')
plt.ylabel('İçerik Sayısı')
plt.xticks(rotation=0)
plt.legend(title='')
plt.show()
```

```
Türkiye'den içerik sayısı: 113
Ülkeler arasındaki sırası: 14

Tür Dağılımı:
type
Movie      83
TV Show    30
Name: count, dtype: int64

En çok görülen 5 kategori:
listed_in
International Movies      80
Comedies                  58
International TV Shows    30
Dramas                    30
TV Dramas                 25
Name: count, dtype: int64

Netflix'e eklenme yılları:
year_added
2016.0     4
2017.0    30
2018.0     6
2019.0    19
2020.0    28
2021.0    26
Name: count, dtype: int64
```

![07_turkiye](images/07_turkiye.png)

**Yorum:** Netflix kataloğunda **Türkiye'den 113 içerik** var (**83 film, 30 dizi**); Türkiye 126 ülke arasında **14. sırada**.
- Türk içeriklerinde **komedi** ağırlıklı: 58 içerik Comedies kategorisinde. Yani Türk filmlerinin büyük kısmı komedi.
- İlk Türk içerikleri **2016**'da eklenmiş (4 dizi). **2017**'de 30 içerikle ilk büyük dalga gelmiş; bu yıl dizilerin payı yüksek. **2019'dan sonra** ise eklenenlerin büyük çoğunluğu **film**.

## Yorumlar

### 1. Kataloğun Yapısı
- Netflix kataloğunda **8.807 içerik** var: **%69,6 film**, **%30,4 dizi**.
- İçerikler 2008-2021 arasında eklenmiş; yapım yılları 1925'e kadar uzanıyor.

### 2. Zaman İçindeki Değişim
- Yıllık eklenen içerik 2015'te 82 iken **2019'da 2.016** ile zirveye çıkmış.
- 2019'dan sonra eklenen **film sayısı azalırken dizi sayısı sabit** kalmış; yeni içeriklerde dizilerin payı artıyor.

### 3. Ülkeler ve Türler
- **126 ülkeden** içerik olsa da **ABD** tüm ülke etiketlerinin **%36,8**'ini oluşturuyor; onu **Hindistan** ve **İngiltere** izliyor.
- En büyük kategori **International Movies (2.752)**. Netflix'in yerel içerik stratejisi hem ülke hem tür analizinde görülüyor.

### 4. Hedef Kitle
- En yaygın yaş sınırı **TV-MA (3.207)**; yetişkin içerik oranı **%45,5**. Netflix'in ana kitlesi yetişkinler ve gençler.

### 5. Süreler
- Filmler ortalama **~100 dakika**; yarısı 87-114 dakika arasında.
- Dizilerin **%67'si tek sezonluk**.

### 6. Türkiye
- Türkiye **113 içerikle** 14. sırada (83 film, 30 dizi); Türk içeriklerinde **komedi** öne çıkıyor.

### 7. Veri Temizliği İçin Çıkarımlar
- Yönetmen sütununun **%29,9**'u boş; yönetmen bazlı analizlerde dikkatli olunmalı.
- 3 satırda süre bilgisi yanlış sütuna (`rating`) kaymıştı; bu satırlar düzeltildi.
- `country` ve `listed_in` sütunlarında bir hücrede birden fazla değer var; analiz öncesi **ayırılması (split/explode)** gerekiyor.

### 8. Makine Öğrenmesi İçin Çıkarım
- `description` ve `listed_in` sütunlarıyla **TF-IDF + kosinüs benzerliği** kullanılarak bir **içerik öneri sistemi** kurulabilir.
- Tür, yaş sınırı ve süre bilgileriyle bir içeriğin film mi dizi mi olduğunu tahmin eden bir **sınıflandırma modeli** eğitilebilir.

---
## Çalıştırma

**Kaggle'da:** *Create → New Notebook → File → Import Notebook* ile `netflix_eda.ipynb` dosyasını yükle, *Add Input* ile [Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows) veri setini ekle ve *Run All* de.

**Kendi bilgisayarında:** `pip install -r requirements.txt`, veri setini Kaggle'dan indir ve notebook'taki dosya yolunu kendi yoluna göre değiştir.

## Veri kaynağı

Netflix Movies and TV Shows — Shivam Bansal, Kaggle.
