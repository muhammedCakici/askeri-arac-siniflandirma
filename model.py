"""
TinyVGG mimarisine dayanan askeri araç sınıflandırma modeli burada tanımlanır.
"""
import torch.nn as nn


class AskeriAracSiniflandirici(nn.Module):
    """
    TinyVGG mimarisi: iki konvolüsyon bloğu ve bir sınıflandırıcı katmandan oluşur.

    Parametreler:
        girdi_kanal_sayisi (int): Girdi görüntüsündeki kanal sayısı (RGB için 3)
        gizli_birim_sayisi (int): Konvolüsyon katmanlarındaki filtre (özellik haritası) sayısı
        cikti_sinif_sayisi (int): Sınıflandırılacak toplam araç sınıfı sayısı
    """

    def __init__(self, girdi_kanal_sayisi: int, gizli_birim_sayisi: int, cikti_sinif_sayisi: int):
        super().__init__()

        self.konv_blok_1 = nn.Sequential(
            nn.Conv2d(in_channels=girdi_kanal_sayisi,
                      out_channels=gizli_birim_sayisi,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=gizli_birim_sayisi,
                      out_channels=gizli_birim_sayisi,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.konv_blok_2 = nn.Sequential(
            nn.Conv2d(in_channels=gizli_birim_sayisi,
                      out_channels=gizli_birim_sayisi,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=gizli_birim_sayisi,
                      out_channels=gizli_birim_sayisi,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # NOT: 128x128 boyutundaki görüntü, iki adet MaxPool2d katmanından
        # geçtikten sonra 32x32 boyutuna düşer (128 -> 64 -> 32).
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=gizli_birim_sayisi * 32 * 32,
                      out_features=cikti_sinif_sayisi)
        )

    def forward(self, x):
        x = self.konv_blok_1(x)
        x = self.konv_blok_2(x)
        x = self.siniflandirici(x)
        return x
