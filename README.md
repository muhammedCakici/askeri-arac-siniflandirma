# Askeri Araç Sınıflandırma (CNN)

TinyVGG mimarisine dayanan, PyTorch ile eğitilmiş basit bir CNN modeli. Görselleri **askeri kamyon, ZPT, tank, hafif araç ve uçaksavar** olmak üzere 5 sınıfa ayırıyor.

![Eğitim Grafiği](assets/egitim_grafigi.png)

## 📌 Proje Hakkında

Bu proje, derin öğrenme alanında yaptığım ilk çalışma. Amacım karmaşık bir model kurmak değil, veri hazırlığından eğitime, değerlendirmeden görselleştirmeye kadar tüm CNN pipeline'ının ana mantığını uçtan uca kavramaktı. Bu yüzden mimariyi bilinçli olarak basit (TinyVGG) tuttum.

## 📊 Veri Seti

Veri seti [Kaggle üzerindeki orijinal veri setinden](https://www.kaggle.com/datasets/amanrajbose/millitary-vechiles) türetilmiştir. Orijinal veri setinde daha fazla sınıf ve dengesiz görsel sayıları bulunuyordu; bu projede:

- Sınıf sayısı **5**'e indirildi: `askeri_kamyon`, `zpt`, `tank`, `hafif_arac`, `ucaksavar`
- Her sınıfa ait görsel sayısı eşitlendi:
  - **Train:** sınıf başına 900 görsel
  - **Test:** sınıf başına 337 görsel

## 🧠 Model Mimarisi

TinyVGG mimarisi kullanıldı:
- 2 konvolüsyon bloğu (her biri: Conv2d → ReLU → Conv2d → ReLU → MaxPool2d)
- 1 sınıflandırıcı katman (Flatten + Linear)

Girdi boyutu: `128x128x3`

## ⚙️ Eğitim Ayarları

| Parametre | Değer |
|---|---|
| Batch Size | 64 |
| Epoch | 20 |
| Öğrenme Oranı | 0.001 |
| Gizli Birim Sayısı | 32 |
| Optimizer | Adam |
| Loss Fonksiyonu | CrossEntropyLoss |
| Cihaz | CUDA (varsa) / CPU |

## 📈 Sonuçlar

20 epoch sonunda:
- **Eğitim Doğruluğu:** ~%57.8
- **Test Doğruluğu:** ~%57.6
- **Eğitim Kaybı:** ~1.12
- **Test Kaybı:** ~1.08

Detaylı epoch geçmişi için [`Epoch_gecmisi.txt`](Epoch_gecmisi.txt) dosyasına bakabilirsiniz.


!!! `ayarlar.py` dosyasındaki `VERI_KOK_DIZINI` değişkenini kendi veri seti yolunuzla güncelleyin, ardından:

```bash
python main.py
```


## 🔧 Geliştirme Fikirleri

Bu proje kasıtlı olarak basit tutuldu. İleride geliştirilebilecek noktalar:

- Sınıf sayısının orijinal veri setindeki gibi artırılması
- Daha derin/gelişmiş bir mimari (ör. ResNet, EfficientNet ile transfer learning) denenmesi
- Veri artırma (augmentation) tekniklerinin genişletilmesi
- Öğrenme oranı zamanlayıcısı (learning rate scheduler) eklenmesi
- Karışıklık matrisi (confusion matrix) ile sınıf bazlı hata analizi

