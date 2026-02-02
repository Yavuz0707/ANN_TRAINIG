# 🧠 MNIST Rakam Tanıma - Yapay Sinir Ağı Projesi

Bu proje, **Görüntü İşleme** ve **Yapay Sinir Ağları (ANN)** tekniklerini kullanarak el yazısı rakamları tanıyan bir derin öğrenme uygulamasıdır. MNIST veri seti üzerinde çalışır ve OpenCV ile görüntü işleme adımlarını içerir.

## 📋 Proje Hakkında

Bu projede:
- **MNIST** veri seti kullanılarak 0-9 arası rakamları tanıyan bir model geliştirilmiştir
- **OpenCV** ile görüntü işleme teknikleri (Histogram Eşitleme, Gaussian Blur, Canny Edge Detection) uygulanmıştır
- **TensorFlow/Keras** ile çok katmanlı bir Yapay Sinir Ağı oluşturulmuştur
- Model performansı görselleştirilmiş ve değerlendirilmiştir

## 🚀 Özellikler

- ✅ Histogram eşitleme ile kontrast artırma
- ✅ Gaussian Blur ile gürültü azaltma
- ✅ Canny Edge Detection ile kenar tespiti
- ✅ 128-64 nöronlu derin ANN mimarisi
- ✅ Dropout katmanları ile overfitting önleme
- ✅ Adam optimizasyon algoritması
- ✅ Eğitim/doğrulama performans grafikleri
- ✅ Test doğruluğu raporlaması

## 🛠️ Gereksinimler

Bu projeyi çalıştırmak için aşağıdaki kütüphanelere ihtiyacınız var:

```bash
tensorflow==2.20.0
opencv-python==4.13.0.90
numpy==2.4.2
matplotlib==3.10.8
```

Tüm gereksinimleri yüklemek için:

```bash
pip install -r requirements.txt
```

## 📦 Kurulum

1. Bu repoyu klonlayın:
```bash
git clone <repo-url>
cd project_1
```

2. Gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt
```

3. Programı çalıştırın:
```bash
python ann.py
```

## 🎯 Nasıl Çalışır?

### 1. Veri Yükleme
MNIST veri seti otomatik olarak indirilir (60.000 eğitim, 10.000 test görüntüsü).

### 2. Görüntü İşleme
Her görüntü üzerinde sırasıyla:
- **Histogram Eşitleme**: Kontrastı artırır
- **Gaussian Blur**: Gürültüyü azaltır
- **Canny Edge Detection**: Kenarları tespit eder
- **Normalizasyon**: 0-1 aralığına ölçeklendirilir

### 3. Model Mimarisi
```
Input Layer:     784 nöron (28x28 piksel)
Hidden Layer 1:  128 nöron (ReLU)
Dropout:         0.5
Hidden Layer 2:  64 nöron (ReLU)
Output Layer:    10 nöron (Softmax)
```

### 4. Eğitim
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Sparse Categorical Crossentropy
- **Epochs**: 50
- **Batch Size**: 32

## 📊 Sonuçlar

Program çalıştırıldığında:
1. Görüntü işleme adımlarını gösteren bir grafik açılır
2. Model eğitim sürecini konsola yazdırır
3. Test doğruluğunu raporlar
4. Loss ve Accuracy grafiklerini gösterir

**Not**: Eğitim sürecinin başlaması için ilk açılan grafik penceresini kapatmalısınız!

## 📈 Model Performansı

Model, işlenmiş MNIST görüntüleri üzerinde yüksek doğruluk oranı elde eder. Eğitim sonunda:
- Test kaybı (Loss)
- Test doğruluğu (Accuracy)

konsola yazdırılır ve grafikler ile görselleştirilir.

## 🎓 Öğrenme Amaçları

Bu proje şunları öğrenmenizi sağlar:
- OpenCV ile görüntü işleme teknikleri
- TensorFlow/Keras ile sinir ağı oluşturma
- Veri ön işleme ve normalizasyon
- Model eğitimi ve değerlendirme
- Overfitting'i önleme stratejileri (Dropout)
- Performans görselleştirme

## 📝 Notlar

- Veri seti boyutu performans nedeniyle sınırlandırılmıştır (10.000 eğitim, 2.000 test)
- İsterseniz `num_train` ve `num_test` değerlerini artırabilirsiniz
- Daha fazla epoch ile daha iyi sonuçlar elde edilebilir

## 🤝 Katkıda Bulunma

Bu proje eğitim amaçlıdır. Önerileriniz için pull request açabilirsiniz!

---

**Geliştirici**: BTK Görüntü İşleme Kursu Projesi  
**Tarih**: 2026
