Proje Raporu: Fiziksel Tıp ve Rehabilitasyon Veri Analizi
Proje: Pusula Talent Academy Data Science Intern Vaka Çalışması
Yazar: Elif Nur Sedef
Tarih: 06.09.2025

1. Projeye Genel Bakış ve Amaç
Bu projenin amacı, fiziksel tıp ve rehabilitasyon kliniğine ait hasta verilerini kullanarak kapsamlı bir Keşifsel Veri Analizi (EDA) yapmak ve veriyi 

TedaviSuresi hedef değişkeni etrafında potansiyel tahminsel modelleme için hazır hale getirmektir. Analiz süreci Python programlama dili ve Pandas, Seaborn, Matplotlib gibi veri bilimi kütüphaneleri kullanılarak yürütülmüştür.



2. Keşifsel Veri Analizi (EDA) Bulguları
Veri setinin yapısını anlamak, anormallikleri tespit etmek ve değişkenler arası ilişkileri ortaya çıkarmak için aşağıdaki analizler yapılmıştır.

2.1. Veri Yapısı ve İlk İnceleme

Veri Boyutu: Veri seti 2235 gözlem (hasta kaydı) ve 13 özellikten oluşmaktadır.

Veri Tipleri: Özellikler incelendiğinde sayısal (Yas, TedaviSuresi, UygulamaSuresi) ve kategorik/metin tabanlı (Cinsiyet, Bolum, Tanilar, Kronik Hastalik vb.) veriler mevcuttur.

TedaviSuresi ve UygulamaSuresi hamda metin olarak tutulur; ön işlemde sırasıyla TedaviSuresi_num (seans sayısı) ve UygulamaSuresi_min (dakika) sütunlarına dönüştürülmüştür.

Karmaşık Sütunlar: Kronik Hastalik ve Alerji sütunlarının, birden fazla değeri içerebilen liste formatında olduğu  ve ön işleme sırasında özel müdahale gerektirdiği tespit edilmiştir.

2.2. Eksik Veri Analizi
Veri setindeki eksik değerlerin oranı sütun bazında incelenmiştir.

Eksik değerlerin en yüksek olduğu sütunlar Alerji (944), KanGrubu (675) ve KronikHastalik (611)’dir. Ayrıca UygulamaYerleri (221), Cinsiyet (169) ve Tanilar (75) sütunlarında da eksikler mevcuttur. Uyruk sütununda eksik değer bulunmamaktadır (0). Eksik değerlerin bazıları “yok/bilinmiyor” semantiği taşıyabileceğinden, ön işleme aşamasında is_missing bayrakları ve uygun imputasyon stratejileriyle ele alınmıştır.

2.3. Değişken Analizi ve Görselleştirme
Sayısal Değişkenler:

Hedef Değişken (TedaviSuresi): Tedavi süresi dağılımı incelendiğinde, verinin sağa çarpık (right-skewed) olduğu görülmüştür. Bu durum, çoğu tedavinin kısa süreli seanslardan oluştuğunu, ancak az sayıda hastanın çok uzun süreli tedavi aldığını göstermektedir. Olası aykırı değerler boxplot ile tespit edilmiştir.

Yaş (Yas): Hasta popülasyonunun yaş dağılımı incelenmiş, belirli yaş gruplarındaki yoğunlaşmalar analiz edilmiştir.

Kategorik Değişkenler:

Yüksek Kardinalite Sorunu: Tanilar ve TedaviAdi sütunlarında benzersiz değer sayısının (kardinalite) çok yüksek olduğu tespit edilmiştir. Bu durum, doğrudan One-Hot Encoding gibi yöntemlerin kullanılmasını verimsiz hale getirecektir.

Sınıf Dağılımları: Bolum bazında hasta sayıları incelenmiş, bazı bölümlerin diğerlerine göre daha yoğun olduğu görülmüştür. Cinsiyet dağılımı dengeliye yakın bulunmuştur.

2.4. İlişki Analizi (Bivariate Analysis)
Bölüm ve Tedavi Süresi: Farklı departmanların (Bolum) ortalama tedavi süreleri (TedaviSuresi) karşılaştırılmıştır. Boxplot analizleri, bazı bölümlerdeki tedavi sürelerinin medyan değerinin diğerlerine göre belirgin şekilde farklı olduğunu ortaya koymuştur.

Yaş ve Tedavi Süresi: Yaş ile tedavi süresi arasında güçlü bir doğrusal ilişki gözlemlenmemiştir.

2.5.Tekrar Kayıtlar ve Çoğul Ziyaretler

Veri setinde benzersiz hasta sayısı 404 olup, aynı hastanın birden fazla ziyareti mevcuttur. Ayrıca tam kopya kayıt sayısı 928’dir. Ham veri korunmuştur; “tam kopya” kayıtlar, veri kaybı riski nedeniyle bu fazda tekilleştirilmemiştir; modelleme aşamasında alan onayıyla ele alınacaktır.
Modelleme yapılırken örnek çakışmalarını önlemek için GroupKFold (grup=HastaNo) önerilir; “tam kopya” satırlar alan onayıyla ayrı bir fazda tekilleştirilebilir.

3. Veri Ön İşleme Adımları
EDA bulguları doğrultusunda, veriyi modellemeye hazır hale getirmek için aşağıdaki temizleme, dönüştürme ve özellik mühendisliği adımları uygulanmıştır.

3.1. Eksik Veri Yönetimi
Kategorik sütunlarda (örn. KanGrubu, Bolum, Cinsiyet) eksikler mod ile doldurulmuştur; Uyruk sütununda eksik gözlenmediği için imputasyona gerek duyulmamıştır. Çok-etiketli alanlarda (Alerji, KronikHastalik) eksikler “yok/bilinmiyor” semantiğiyle işaretlenmiş ve is_missing bayrakları oluşturulmuştur.

Liste Tipi Değişkenler (Alerji, Kronik Hastalik): Eksik (NaN) değerler, hastanın ilgili duruma sahip olmadığını belirtmek için "Yok" veya "Bilinmiyor" string ifadesi ile değiştirilmiştir.

3.2. Özellik Mühendisliği (Feature Engineering)
Kronik Hastalık Sayısı: Kronik Hastalik sütunundaki virgülle ayrılmış liste yapısı analiz edilerek, her hasta için toplam kronik hastalık sayısı hesaplanmış ve KronikHastalikSayisi adında yeni bir sayısal özellik oluşturulmuştur.

Alerji Durumu: Alerji sütunu, hastanın herhangi bir alerjisi olup olmadığını gösteren ikili (binary) bir özelliğe (Alerji_VarMi) dönüştürülmüştür (0: Yok, 1: Var).

KronikHastalik, Alerji, Tanilar, UygulamaYerleri çok-etiketli kolonları için top-K binarizasyon uygulanmış; eşlikçi metrikler (__other_count, __is_missing) eklenmiştir.

TedaviAdi metninden domain sinyalleri çıkarılmıştır: TedaviSide__{sag,sol,bilateral}, TedaviPhase__{postop,preop,rehab,izometrik}, TedaviRegion__{omuz,diz,kalca,dirsek,el_bilegi,ayak_bilegi,servikal,lumbal,torakal}.

3.3. Kategorik Değişken Kodlaması (Encoding)

Düşük/orta kardinaliteli kategorikler için One-Hot Encoding ve eksik değer bayrakları kullanılmıştır (örn. Cinsiyet, KanGrubu, Uyruk, Bolum). Yüksek kardinaliteli alanlarda rare-cap/top-K ile boyut kontrolü yapılmıştır.

3.4. Sızıntı Önlemleri ve Eğitim Artefaktları

Hedef sızıntısı önlemek için TedaviSuresi_num özellik setine dahil edilmemiş, yalnızca hedef (y) olarak üretilmiştir.

Kimlik sızıntısı önlemek için HastaNo özelliklerden çıkarılmış, yalnızca gruplu çapraz doğrulama (GroupKFold) için grup anahtarı olarak verilmiştir.

Bu fazda üretilen dosyalar:
Özellik matrisi (no-leak): data/processed/.../features_processed.csv
Hedef (y): data/processed/.../target_y_TedaviSuresi_num.csv
Grup anahtarı (HastaNo): data/processed/.../groups_HastaNo.csv

Not: Yüksek kardinaliteli alanlarda (Tanilar, TedaviAdi) boyut kontrolü için top-K, rare-cap ve domain sinyalleri (Side/Phase/Region) uygulanmıştır.


4. Sonuç ve Değerlendirme
Tüm adımlar tamamlandığında, ham veri seti temizlenmiş, dönüştürülmüş ve yapılandırılmış bir formata getirilmiştir. Eksik veriler yönetilmiş, metin tabanlı verilerden yeni anlamlı özellikler türetilmiş ve tüm değişkenler sayısal formata dönüştürülmüştür.

Proje yapısı incelendiğinde, analizlerin 01_eda.ipynb dosyasında yapıldığı ve tekrar kullanılabilir fonksiyonların utils.py, preprocess.py gibi ayrı modüllere taşındığı görülmüştür. Bu yaklaşım, PDF'te belirtilen "Pipeline Level Code"  beklentisini karşılayarak kodun modülerliğini ve yeniden kullanılabilirliğini artırmaktadır. Hazırlanan veri seti, 

TedaviSuresi tahmini yapacak makine öğrenimi modellerinin geliştirilmesi için hazırdır.