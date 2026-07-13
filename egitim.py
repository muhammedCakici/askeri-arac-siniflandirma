"""
Modelin eğitim (train) ve test (değerlendirme) döngülerini içerir.
"""
import torch
from tqdm.auto import tqdm


def egitim_adimi(model, veri_yukleyici, kayip_fn, optimizer, cihaz):
    """Modeli bir epoch boyunca eğitir; ortalama kayıp ve doğruluğu döndürür."""
    model.train()
    egitim_kaybi, egitim_dogrulugu = 0, 0

    for X, y in veri_yukleyici:
        X, y = X.to(cihaz), y.to(cihaz)

        # 1. İleri yayılım (forward pass)
        tahmin = model(X)

        # 2. Kayıp hesaplama
        kayip = kayip_fn(tahmin, y)
        egitim_kaybi += kayip.item()

        # 3. Gradyanları sıfırla
        optimizer.zero_grad()

        # 4. Geri yayılım (backpropagation)
        kayip.backward()

        # 5. Ağırlıkları güncelle
        optimizer.step()

        # Doğruluk (accuracy) hesaplama
        tahmin_sinifi = torch.argmax(torch.softmax(tahmin, dim=1), dim=1)
        egitim_dogrulugu += (tahmin_sinifi == y).sum().item() / len(tahmin)

    egitim_kaybi /= len(veri_yukleyici)
    egitim_dogrulugu /= len(veri_yukleyici)
    return egitim_kaybi, egitim_dogrulugu


def test_adimi(model, veri_yukleyici, kayip_fn, cihaz):
    """Test veri seti üzerinde modeli değerlendirir; ortalama kayıp ve doğruluğu döndürür."""
    model.eval()
    test_kaybi, test_dogrulugu = 0, 0

    with torch.inference_mode():
        for X, y in veri_yukleyici:
            X, y = X.to(cihaz), y.to(cihaz)

            tahmin_logit = model(X)

            kayip = kayip_fn(tahmin_logit, y)
            test_kaybi += kayip.item()

            tahmin_sinifi = tahmin_logit.argmax(dim=1)
            test_dogrulugu += (tahmin_sinifi == y).sum().item() / len(tahmin_sinifi)

    test_kaybi /= len(veri_yukleyici)
    test_dogrulugu /= len(veri_yukleyici)
    return test_kaybi, test_dogrulugu


def modeli_egit(model, train_veri_yukleyici, test_veri_yukleyici, optimizer, kayip_fn, cihaz, epok_sayisi):
    """
    Modeli belirtilen epoch sayısı kadar eğitir ve her epoch sonunda test eder.
    Her epoch'taki kayıp/doğruluk değerlerini içeren bir sözlük döndürür.
    """
    sonuclar = {"egitim_kaybi": [], "egitim_dogrulugu": [], "test_kaybi": [], "test_dogrulugu": []}

    for epok in tqdm(range(epok_sayisi)):

        egitim_kaybi, egitim_dogrulugu = egitim_adimi(model, train_veri_yukleyici, kayip_fn, optimizer, cihaz)
        test_kaybi, test_dogrulugu = test_adimi(model, test_veri_yukleyici, kayip_fn, cihaz)

        print(f"Epok {epok + 1} | "
              f"egitim_kaybi: {egitim_kaybi:.4f} | egitim_dogrulugu: {egitim_dogrulugu:.4f} | "
              f"test_kaybi: {test_kaybi:.4f} | test_dogrulugu: {test_dogrulugu:.4f}")

        sonuclar["egitim_kaybi"].append(egitim_kaybi)
        sonuclar["egitim_dogrulugu"].append(egitim_dogrulugu)
        sonuclar["test_kaybi"].append(test_kaybi)
        sonuclar["test_dogrulugu"].append(test_dogrulugu)

    save_path = "/content/Askeri_Arac_Siniflandirma/tinyvgg_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\n[+] Model başarıyla kaydedildi: {save_path}")


    return sonuclar
