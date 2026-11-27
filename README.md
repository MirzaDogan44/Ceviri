# Çeviri — Oyun altyazılarını anlık Türkçeye çevirme

> **Durum: geliştirme aşamasında.** Hazır olanlar: **1. aşama** (alan seçimi + ekran yakalama),
> **2. aşama** (OCR). Çeviri ve ekran üstü pencere sonraki aşamalarda eklenecek.

## Gereksinimler

- Windows 10/11
- Python **3.11** (önerilen; 3.12 de olur). <https://www.python.org/downloads/> — kurarken "Add python.exe to PATH" kutusunu işaretle.
- Oyun **"Kenarlıksız pencere" (Borderless / Windowed Fullscreen)** modunda olmalı. Tam ekran (exclusive fullscreen) modunda çeviri penceresi oyunun üstünde görünmez.

## Kurulum

Komut İstemi'ni (cmd) proje klasöründe aç:

```bat
python -m venv .venv
.venv\Scripts\activate
```

**1) PyTorch (CUDA) kurulumu** — OCR'ın ekran kartında çalışması için şart.
<https://pytorch.org/get-started/locally/> adresinde şunları seç:
*Stable · Windows · Pip · Python · CUDA (listelenen en yeni CUDA sürümü)* ve sayfanın verdiği
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX` komutunu çalıştır.
(RTX 40 serisi, sayfadaki tüm CUDA 12.x / 13.x seçenekleriyle çalışır. NVIDIA sürücün güncel olmalı.)

Kontrol: `python -c "import torch; print(torch.cuda.is_available())"` → `True` yazmalı.

> Yanlışlıkla işlemci sürümü kurulduysa (`False` yazıyorsa): `pip uninstall -y torch torchvision`
> yapıp yukarıdaki komutu tekrar çalıştır.

**2) Diğer paketler**

```bat
pip install -r requirements.txt
```

## 1. aşama testi: alan seçimi ve yakalama

```bat
python test_yakalama.py
```

1. Ekranın donmuş bir görüntüsü karartılmış olarak açılır.
2. Fareyle altyazının çıktığı alanı çiz (tekrar çizerek düzeltebilirsin).
   **Enter** (veya çift tık) onaylar, **Esc** (veya sağ tık) vazgeçer.
3. Alan `config.json` dosyasına kaydedilir; bir dahaki sefere tekrar sorulmaz.
   Yeniden seçmek için: `python test_yakalama.py --sec`
4. Program 20 saniye boyunca alanı yakalar. Bu sırada oyunu oynat veya altyazılı bir video aç.
   Konsolda her 2 saniyede bir şunlar görünür:
   - `yakalama`: bir karenin kaç ms'de alındığı
   - `fark`: değişiklik kontrolünün kaç ms sürdüğü
   - `kare`: saniyedeki kare sayısı, `ekran_ayni`: ekranda hiçbir şey değişmediği için atlanan kareler
   - `degisti`: altyazının değiştiği (ileride OCR çalışacak olan) kareler
5. Değişiklik algılanan kareler `debug_kareler/` klasörüne kaydedilir:
   `*_gri.png` yakalanan görüntü, `*_maske.png` programın "yazı" saydığı pikseller (beyaz).
   Maskede altyazı harfleri net görünmeli, arka plan siyah olmalı.

## 2. aşama testi: OCR

```bat
python test_ocr.py
```
Oyun gerekmez: program kendi ürettiği 5 örnek altyazıyı 30'ar kez okur, her birinin süresini ve
doğru okunup okunmadığını yazar. İlk çalıştırmada EasyOCR modeli (~15 MB) indirilir, internet gerekir.
En üstte ekran kartının adı görünmeli; "GÖRMÜYOR" uyarısı çıkarsa PyTorch kurulumunu tekrarla.

Diğer kullanımlar:

```bat
python test_ocr.py --resim altyazi.png   :: kırpılmış bir altyazı görüntüsünü oku
python test_ocr.py --canli               :: seçili alandan 30 sn canlı oku
```
`--canli` modunda her altyazı için **yakalanmasından OCR'ın bitmesine kadar geçen süre** (ms) yazılır.

**Nasıl çalışıyor:** Görüntü siyah-beyaza çevrilir (parlak pikseller = yazı). Satırlar, her piksel
satırındaki yazı miktarına bakılarak bulunur, yani ayrı bir "metin algılama" modeli çalışmaz.
Ekran kartında sadece EasyOCR'ın *tanıma* modeli çalışır. Altyazı değişmediyse OCR hiç çalışmaz.

**Bilinen sınırlama:** EasyOCR kelimeleri iyi okur ama noktalamada hata yapabilir (`!` → `l`,
`.` → `:`). Sondaki `:` otomatik olarak `.` yapılır.

## Ayarlar (`config.json`)

İlk çalıştırmada oluşturulur.

| Anahtar | Varsayılan | Açıklama |
|---|---|---|
| `region` | `null` | Altyazı alanı `[sol, üst, sağ, alt]` (fiziksel piksel). `null` ise seçim ekranı açılır. |
| `monitor` | `0` | Yakalanan monitör (0 = birincil). |
| `capture_fps` | `15` | Saniyedeki yakalama sayısı. |
| `font_size` | `30` | Türkçe yazının boyutu. |
| `debug` | `false` | Adım sürelerini konsola yaz. |
| `text_threshold` | `180` | Bu parlaklıktan (0-255) açık pikseller "yazı" sayılır. Maskede arka plan da beyaz çıkıyorsa yükselt, harfler eksik çıkıyorsa düşür. |
| `change_ratio` | `0.004` | Yazı maskesinin bu oranı değişirse "yeni altyazı" sayılır. |
| `min_text_ratio` | `0.002` | Maskede bundan az yazı varsa alan "boş" sayılır (çeviri kaldırılır). |
| `ocr_engine` | `"easyocr"` | OCR motoru. |
| `ocr_gpu` | `true` | OCR ekran kartında çalışsın. |
| `min_confidence` | `0.3` | Bu güvenin (0-1) altında okunan satırlar atılır (arka plandaki parlak nesnelerden çıkan anlamsız yazılar). |

## Geliştirici testleri

Windows gerektirmeyen mantık testleri:

```bat
pip install pytest
python -m pytest tests
```
