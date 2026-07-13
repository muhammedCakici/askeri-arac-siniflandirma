"""
Proje genelinde kullanılan sabit değerleri ve genel ayarları içerir.
Diğer tüm dosyalar bu ayarları buradan içe aktarır.
"""

import torch

# ---- Veri seti dizin yolları ----
VERI_KOK_DIZINI = "/content/drive/MyDrive/Askeri_Arac_Siniflandirma"
VERI_ALT_KLASORU = "dataset"

# ---- Görüntü ön işleme ayarları ----
GORUNTU_BOYUTU = (128, 128)

# ---- Eğitim ayarları ----
BATCH_SAYISI = 64
EPOK_SAYISI = 20
OGRENME_ORANI = 0.001
GIZLI_BIRIM_SAYISI = 32

# ---- Cihaz seçimi (varsa GPU, yoksa CPU kullanılır) ----
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"