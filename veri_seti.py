"""
Veri setinin kontrol edilmesi, dönüştürülmesi (transform) ve
DataLoader nesnelerinin oluşturulmasıyla ilgili tüm işlemler burada yer alır.
"""
import os
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

from ayarlar import VERI_KOK_DIZINI, VERI_ALT_KLASORU, GORUNTU_BOYUTU, BATCH_SAYISI


def veri_kontrol(yol: Path):
    """Verilen dizin altındaki alt klasör ve resim sayılarını ekrana yazdırır."""
    for dosya_yolu, alt_klasorler, fotolar in os.walk(yol):
        print(f"Alt klasör sayısı: {len(alt_klasorler)} | "
              f"Resim sayısı: {len(fotolar)} | "
              f"Dizin: {dosya_yolu}")


def veri_setlerini_olustur():
    """
    Eğitim ve test veri setlerini oluşturur ve gerekli dönüşümleri uygular.

    Döndürür:
        train_verisi, test_verisi, sinif_isimleri
    """
    veri_yolu = Path(VERI_KOK_DIZINI)
    foto_yolu = veri_yolu / VERI_ALT_KLASORU

    train_yolu = foto_yolu / "train"
    test_yolu = foto_yolu / "test"

    # Eğitim verisi için veri çoğaltma (augmentation) içeren dönüşümler
    train_donusturme = transforms.Compose([
        transforms.Resize(size=GORUNTU_BOYUTU),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor()
    ])

    # Test verisi için sadece boyutlandırma ve tensöre çevirme yapılır
    test_donusturme = transforms.Compose([
        transforms.Resize(size=GORUNTU_BOYUTU),
        transforms.ToTensor()
    ])

    train_verisi = datasets.ImageFolder(root=train_yolu, transform=train_donusturme)
    test_verisi = datasets.ImageFolder(root=test_yolu, transform=test_donusturme)

    sinif_isimleri = train_verisi.classes

    return train_verisi, test_verisi, sinif_isimleri


def veri_yukleyicileri_olustur(train_verisi, test_verisi):
    """Eğitim ve test veri setlerinden DataLoader nesneleri oluşturur."""
    train_veri_yukleyici = DataLoader(dataset=train_verisi,
                                       batch_size=BATCH_SAYISI,
                                       shuffle=True)

    test_veri_yukleyici = DataLoader(dataset=test_verisi,
                                      batch_size=BATCH_SAYISI,
                                      shuffle=False)

    return train_veri_yukleyici, test_veri_yukleyici
