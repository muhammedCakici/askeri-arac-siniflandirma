"""
Eğitim sonuçlarının (kayıp ve doğruluk) grafiklerle görselleştirilmesi.
"""
import matplotlib.pyplot as plt


def sonuclari_ciz(sonuclar: dict):
    """Eğitim/test kaybı ve doğruluğunu epoch bazında iki ayrı grafikte çizdirir."""
    epok_araligi = range(len(sonuclar["egitim_kaybi"]))

    plt.figure(figsize=(12, 5))

    # Kayıp (loss) grafiği
    plt.subplot(1, 2, 1)
    plt.plot(epok_araligi, sonuclar["egitim_kaybi"], label="egitim_kaybi")
    plt.plot(epok_araligi, sonuclar["test_kaybi"], label="test_kaybi")
    plt.title("Kayıp (Loss)")
    plt.xlabel("Epok")
    plt.legend()

    # Doğruluk (accuracy) grafiği
    plt.subplot(1, 2, 2)
    plt.plot(epok_araligi, sonuclar["egitim_dogrulugu"], label="egitim_dogrulugu")
    plt.plot(epok_araligi, sonuclar["test_dogrulugu"], label="test_dogrulugu")
    plt.title("Doğruluk (Accuracy)")
    plt.xlabel("Epok")
    plt.legend()

    # plt.show()  <- bunu kaldır veya yorum satırı yap
    
    # Grafiği dosya olarak kaydet
    kayit_yolu = "/content/Askeri_Arac_Siniflandirma/egitim_grafigi.png"
    plt.savefig(kayit_yolu, bbox_inches='tight', dpi=150)
    print(f"\n[+] Eğitim grafikleri başarıyla kaydedildi: {kayit_yolu}")
