# 🫁 Yapay Zeka Destekli Zatürre (Pneumonia) Teşhis Sistemi

![Banner](https://github.com/ieee8023/covid-chestxray-dataset/raw/master/images/example_covid.jpeg)
*(Örnek Temsili Görsel: Sol tarafta sağlıklı, sağ tarafta enfekte ciğer yapısı)*

## 🎯 Projenin Amacı
Zatürre (Pneumonia), dünya genelinde çocuk ve yaşlı ölümlerinin önde gelen sebeplerinden biridir. Erken teşhis hayat kurtarır ancak röntgen görüntülerinin analizi uzman radyologlar için bile zaman alıcı olabilir.

Bu projenin amacı:
1.  **Hız:** Akciğer röntgen görüntülerini saniyeler içinde analiz etmek.
2.  **Karar Destek:** Doktorlara teşhis koyarken "%98 olasılıkla Zatürre" gibi sayısal bir dayanak sunmak.
3.  **Erişilebilirlik:** Uzman doktor sayısının az olduğu bölgelerde ön teşhis aracı olarak kullanılabilmek.

---

## ⚙️ Projenin Özellikleri ve Yetenekleri

### 1. Dengesiz Veri Seti Yönetimi (Smart Training)
Gerçek hayatta hasta sayısı ile sağlıklı insan sayısı eşit değildir. Veri setimizde de (3875 Hasta, 1341 Sağlıklı) bir dengesizlik vardı.
* **Çözüm:** `Class Weights` tekniği kullanıldı. Model, sağlıklı (azınlık) bir insana yanlış teşhis koyduğunda **3 kat daha fazla ceza puanı** alarak eğitildi. Bu sayede modelin "ezbere hasta deme" riski ortadan kaldırıldı.

### 2. Veri Çoğaltma (Data Augmentation)
Modelin sadece elindeki resimleri ezberlememesi için eğitim sırasında resimler manipüle edildi:
* 🔄 Rastgele Döndürme (Random Rotation)
* ↔️ Aynalama (Horizontal Flip)
* 🔍 Yakınlaştırma/Uzaklaştırma (Zoom)
* Böylece model, röntgen yamuk da çekilse, ters de dursa tanımayı öğrendi.

### 3. Kullanıcı Dostu Arayüz (GUI)
Sadece kod üzerinden değil, geliştirilen `tahmin.py` arayüzü sayesinde bilgisayardan herhangi bir `.jpg` veya `.png` dosyası seçilerek anlık test yapılabilir.

---

## 🛠️ Nasıl Çalışır? (Teknik Mimari)

Proje, insan beyninin görme merkezini taklit eden **Evrişimli Sinir Ağları (CNN - Convolutional Neural Networks)** mimarisini kullanır.

### 🧠 Modelin Çalışma Adımları:

1.  **Giriş (Input):** Röntgen görüntüsü sisteme yüklenir ve 150x150 piksel boyutuna getirilir.
2.  **Özellik Çıkarma (Feature Extraction - Conv2D):**
    * İlk katmanlar resimdeki basit çizgileri ve kenarları bulur.
    * Orta katmanlar kaburga kemiklerini ve ciğer boşluğunu algılar.
    * Son katmanlar ciğerdeki "bulanıklık" (zatürre izi) gibi karmaşık dokuları tespit eder.
3.  **Havuzlama (MaxPooling):** Resmin boyutu küçültülürken en belirgin özellikler korunur (Gereksiz detaylar atılır).
4.  **Karar Verme (Classification):** Çıkarılan tüm özellikler düzleştirilir (Flatten) ve yapay sinir ağına verilir. Ağ, bu özelliklere bakarak % kaç ihtimalle hasta olduğuna karar verir.

![CNN Architecture Diagram](https://miro.medium.com/v2/resize:fit:1400/1*uAeANQIOQPqWZnnuH-VEyw.jpeg)
*(Modelin katman yapısını temsil eden şema)*

---

## 📸 Ekran Görüntüleri ve Sonuçlar


### 1. Test Sonucu (Örnek)
Sistemin sağlıklı ve hasta bireyleri ayırt ettiği örnek bir test ekranı:

| Zatürreli Hasta Tespiti | Sağlıklı Birey Tespiti |
| :---: | :---: |
| ![Zatürre Örneği](images/person38_bacteria_196.jpeg) | ![Normal Örnek](images/IM-0475-0001.jpeg) |
| *Modelin Zatürre tespiti* |                                        *Modelin Sağlıklı tespiti* |

## 📊 Eğitim Sonuçları

Aşağıdaki grafikte, modelin eğitim süreci boyunca gösterdiği performans görülmektedir. 
* **Mavi Çizgi (Train):** Modelin eğitim verisindeki başarısı.
* **Turuncu Çizgi (Test/Validation):** Modelin hiç görmediği verilerdeki başarısı. İki çizginin birbirine yakın olması, modelin başarılı bir şekilde öğrendiğini gösterir.
![Başarı Grafiği](basari_grafigi.png)

---

## 🚀 Kurulum

1.  Gerekli kütüphaneleri yükleyin:
    ```bash
    pip install torch torchvision matplotlib pillow
    ```
2.  Modeli eğitin:
    ```bash
    python train.py
    ```
3.  Arayüzü başlatın ve test edin:
    ```bash
    python tahmin.py
    ```

---
**Geliştirici:** [Mehmet Ferhat Ecer (20703029)]
**Ders:** Yapay Sinir Ağları Final Projesi
