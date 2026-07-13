"""
Projenin ana çalışma dosyası.
Veri hazırlığından model eğitimine ve sonuç görselleştirmeye kadar
tüm adımları sırasıyla çalıştırır.

Google Colab'da çalıştırmak için (proje klasörü sys.path'e eklendikten sonra):
    !python main.py
veya notebook hücresi içinde:
    %run main.py
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchinfo import summary

from ayarlar import CIHAZ, EPOK_SAYISI, GIZLI_BIRIM_SAYISI, OGRENME_ORANI, VERI_KOK_DIZINI, VERI_ALT_KLASORU
from veri_seti import veri_kontrol, veri_setlerini_olustur, veri_yukleyicileri_olustur
from model import AskeriAracSiniflandirici
from egitim import modeli_egit
from gorsellestirme import sonuclari_ciz


def main():
    # 1. Veri setini kontrol et (klasör/resim sayılarını göster)
    foto_yolu = Path(VERI_KOK_DIZINI) / VERI_ALT_KLASORU
    veri_kontrol(foto_yolu)

    # 2. Veri setlerini ve sınıf isimlerini oluştur
    train_verisi, test_verisi, sinif_isimleri = veri_setlerini_olustur()
    print(f"\nSınıflar: {sinif_isimleri}")
    print(f"Eğitim örneği sayısı: {len(train_verisi)} | Test örneği sayısı: {len(test_verisi)}")

    # 3. DataLoader'ları oluştur
    train_veri_yukleyici, test_veri_yukleyici = veri_yukleyicileri_olustur(train_verisi, test_verisi)

    # 4. Modeli oluştur ve özetini yazdır
    print(f"\nKullanılan cihaz: {CIHAZ}")
    model = AskeriAracSiniflandirici(girdi_kanal_sayisi=3,
                                      gizli_birim_sayisi=GIZLI_BIRIM_SAYISI,
                                      cikti_sinif_sayisi=len(sinif_isimleri)).to(CIHAZ)
    summary(model, input_size=[1, 3, 128, 128])

    # 5. Kayıp fonksiyonunu ve optimizer'ı tanımla
    kayip_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=OGRENME_ORANI)

    # 6. Modeli eğit
    sonuclar = modeli_egit(model=model,
                            train_veri_yukleyici=train_veri_yukleyici,
                            test_veri_yukleyici=test_veri_yukleyici,
                            optimizer=optimizer,
                            kayip_fn=kayip_fn,
                            cihaz=CIHAZ,
                            epok_sayisi=EPOK_SAYISI)

    # 7. Eğitim sonuçlarını görselleştir
    sonuclari_ciz(sonuclar)


if __name__ == "__main__":
    main()
