# MNIST Rakam Sınıflandırma - Yapay Sinir Ağları (ANN)

Bu proje, MNIST veri seti kullanılarak el yazısı rakamların (0-9) yapay sinir ağları (ANN) ile sınıflandırılmasını gerçekleştirmektedir. Proje, görüntü işleme teknikleri ve derin öğrenme yöntemlerini birleştirerek yüksek doğrulukta rakam tanıma sistemi oluşturmayı amaçlamaktadır.

## 📋 İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Özellikler](#özellikler)
- [Teknolojiler](#teknolojiler)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Veri Seti](#veri-seti)
- [Model Mimarisi](#model-mimarisi)
- [Görüntü İşleme Aşamaları](#görüntü-işleme-aşamaları)
- [Sonuçlar](#sonuçlar)

## 🎯 Proje Hakkında

Bu proje, BTK Görüntü İşleme eğitimi kapsamında geliştirilmiş olup, klasik makine öğrenmesi ve görüntü işleme tekniklerini kullanarak MNIST veri setindeki el yazısı rakamları sınıflandırmaktadır.

### Temel Amaç
Yapay Sinir Ağları (ANN) kullanarak 28x28 piksel boyutundaki siyah-beyaz rakam görüntülerini yüksek doğrulukla tanımlamak ve sınıflandırmak.

## ✨ Özellikler

- **Gelişmiş Görüntü İşleme**: Histogram eşitleme, Gaussian bulanıklaştırma ve Canny kenar tespiti
- **Derin Öğrenme Modeli**: Çok katmanlı yapay sinir ağı mimarisi
- **Dropout Regularizasyonu**: Aşırı öğrenmeyi (overfitting) önleme
- **Görselleştirme**: Eğitim sürecinin ve görüntü işleme aşamalarının detaylı görselleştirilmesi
- **Yüksek Doğruluk**: Optimize edilmiş model parametreleri ile yüksek sınıflandırma başarısı

## 🛠 Teknolojiler

### Temel Kütüphaneler

- **TensorFlow/Keras**: Yapay sinir ağı modeli oluşturma ve eğitim
- **OpenCV (cv2)**: Görüntü işleme operasyonları
- **NumPy**: Sayısal işlemler ve matris operasyonları
- **Matplotlib**: Veri görselleştirme ve grafik oluşturma

### Python Versiyonu
- Python 3.x (önerilen: 3.8+)

## 📦 Kurulum

### 1. Depoyu Klonlayın veya İndirin

```bash
git clone <repository-url>
cd Ann_ile_Rakamlari_Siniflandirma
```

### 2. Sanal Ortam Oluşturun (Önerilen)

```bash
python -m venv venv
```

**Windows için:**
```bash
venv\Scripts\activate
```

**Linux/Mac için:**
```bash
source venv/bin/activate
```

### 3. Gerekli Kütüphaneleri Yükleyin

```bash
pip install -r requirements.txt
```

### Temel Bağımlılıklar

```
tensorflow==2.20.0
opencv-python==4.13.0.90
numpy==2.0.2
matplotlib==3.9.4
keras==3.10.0
```

## 🚀 Kullanım

Projeyi çalıştırmak için:

```bash
python ann.py
```

### Program Çıktıları

1. **Görüntü İşleme Aşamaları**: Orijinal, histogram eşitleme, Gaussian blur ve Canny kenar tespiti görselleştirmesi
2. **Model Özeti**: Sinir ağı mimarisinin detaylı yapısı
3. **Eğitim Süreci**: Her epoch için eğitim ve doğrulama kayıp/doğruluk değerleri
4. **Test Sonuçları**: Final test kaybı ve doğruluk oranı
5. **Performans Grafikleri**: Eğitim ve doğrulama kayıp/doğruluk grafikleri

## 📊 Veri Seti

### MNIST Veri Seti

- **Toplam Sınıf Sayısı**: 10 (0-9 arası rakamlar)
- **Görüntü Boyutu**: 28x28 piksel
- **Renk Formatı**: Grayscale (siyah-beyaz)
- **Eğitim Verisi**: 60,000 görüntü
- **Test Verisi**: 10,000 görüntü

MNIST, el yazısı rakam tanıma için en yaygın kullanılan benchmark veri setlerinden biridir ve makine öğrenmesi algoritmalarının test edilmesi için ideal bir başlangıç noktasıdır.

## 🏗 Model Mimarisi

### Yapay Sinir Ağı Katmanları

```
Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
Dense (128 neurons)          (None, 128)               100,480   
  - Activation: ReLU
  - Input Shape: (784,)
_________________________________________________________________
Dropout (0.5)                (None, 128)               0         
_________________________________________________________________
Dense (64 neurons)           (None, 64)                8,256     
  - Activation: ReLU
_________________________________________________________________
Dense (10 neurons)           (None, 10)                650       
  - Activation: Softmax
=================================================================
```

### Model Parametreleri

- **Optimizer**: Adam (learning_rate=0.001)
- **Loss Function**: Sparse Categorical Crossentropy
- **Metrics**: Accuracy
- **Epochs**: 50
- **Batch Size**: 32
- **Dropout Rate**: 0.5 (overfitting önleme)

### Katman Açıklamaları

1. **Giriş Katmanı (Dense - 128 nöron)**
   - 784 boyutlu giriş (28x28 piksel düzleştirilmiş)
   - ReLU aktivasyon fonksiyonu
   - 100,480 eğitilebilir parametre

2. **Dropout Katmanı**
   - %50 dropout oranı
   - Overfitting'i önlemek için rastgele nöronları devre dışı bırakır

3. **Gizli Katman (Dense - 64 nöron)**
   - ReLU aktivasyon fonksiyonu
   - 8,256 eğitilebilir parametre

4. **Çıkış Katmanı (Dense - 10 nöron)**
   - Softmax aktivasyon fonksiyonu
   - 10 sınıf için olasılık dağılımı
   - 650 eğitilebilir parametre

## 🖼 Görüntü İşleme Aşamaları

Proje, her görüntüye aşağıdaki işlemleri sırasıyla uygular:

### 1. Histogram Eşitleme (Histogram Equalization)
```python
cv2.equalizeHist(img)
```
- **Amaç**: Görüntü kontrastını iyileştirme
- **Fayda**: Düşük kontrastlı görüntülerdeki detayları belirginleştirir

### 2. Gaussian Blur (Gaussian Bulanıklaştırma)
```python
cv2.GaussianBlur(img, (5,5), 0)
```
- **Amaç**: Gürültü azaltma
- **Kernel Boyutu**: 5x5
- **Fayda**: Kenar tespitinde yanlış pozitifleri azaltır

### 3. Canny Kenar Tespiti (Canny Edge Detection)
```python
cv2.Canny(img, 50, 150)
```
- **Alt Eşik**: 50
- **Üst Eşik**: 150
- **Fayda**: Rakamların konturlarını ve önemli özelliklerini çıkarır

### 4. Düzleştirme ve Normalizasyon
```python
features = img_edges.flatten() / 255.0
```
- **Düzleştirme**: 28x28 → 784 boyutlu vektör
- **Normalizasyon**: 0-255 aralığından 0-1 aralığına dönüştürme
- **Fayda**: Sinir ağı eğitimini hızlandırır ve stabilize eder

## 📈 Sonuçlar

### Beklenen Performans

Model, doğru şekilde eğitildiğinde aşağıdaki performans metriklerine ulaşabilir:

- **Test Doğruluğu**: ~95-98%
- **Eğitim Süresi**: GPU kullanımına bağlı olarak 5-15 dakika
- **Convergence**: Genellikle 30-40 epoch civarında

### Performans Grafikleri

Program çalıştırıldığında iki ana grafik üretilir:

1. **Loss (Kayıp) Grafiği**
   - Eğitim kaybı (Training Loss)
   - Doğrulama kaybı (Validation Loss)
   - Epoch bazında değişim

2. **Accuracy (Doğruluk) Grafiği**
   - Eğitim doğruluğu (Training Accuracy)
   - Doğrulama doğruluğu (Validation Accuracy)
   - Epoch bazında değişim

### Örnek Çıktı

```
Test loss: 0.0823, Test accuracy: 0.9756
```

## 🔍 Kod Yapısı

### Ana Fonksiyonlar

#### `preprocess_image(img)`
Tek bir görüntüye tüm ön işleme adımlarını uygular.

**Parametreler:**
- `img`: 28x28 boyutunda NumPy array

**Dönüş:**
- 784 boyutlu normalize edilmiş özellik vektörü

**İşlem Adımları:**
1. Histogram eşitleme
2. Gaussian blur
3. Canny kenar tespiti
4. Düzleştirme ve normalizasyon

## 🎓 Öğrenme Kaynakları

Bu proje aşağıdaki konuları öğrenmek isteyenler için idealdir:

- Yapay Sinir Ağları (ANN) temelleri
- Görüntü işleme teknikleri
- TensorFlow/Keras kullanımı
- Model eğitimi ve değerlendirme
- Overfitting önleme teknikleri (Dropout)
- Veri ön işleme ve normalizasyon

## 🤝 Katkıda Bulunma

Bu proje eğitim amaçlı geliştirilmiştir. İyileştirme önerileri ve katkılar memnuniyetle karşılanır.

## 📝 Notlar

- Model her çalıştırmada yeniden eğitilir (model kaydedilmemektedir)
- Daha iyi sonuçlar için epoch sayısı artırılabilir
- GPU kullanımı eğitim süresini önemli ölçüde azaltır
- Farklı görüntü işleme parametreleri denenerek sonuçlar iyileştirilebilir

## 🐛 Bilinen Sorunlar

- `plt.tight_layout` satırında parantez eksikliği (satır 84)
  - Düzeltme: `plt.tight_layout()` olmalı

## 📧 İletişim

Sorularınız veya geri bildirimleriniz için lütfen iletişime geçin.

---

**Geliştirici**: BTK Görüntü İşleme Eğitimi Projesi  
**Tarih**: 2026  
**Lisans**: Eğitim Amaçlı
