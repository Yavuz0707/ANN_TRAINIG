# 1. GEREKLİ KÜTÜPHANELERİ İÇE AKTARMA
import cv2  # OpenCV: Görüntü işleme işlemleri için
import numpy as np  # NumPy: Sayısal matris işlemleri için
import matplotlib.pyplot as plt  # Matplotlib: Grafikleri çizdirmek için

# TensorFlow ve Keras kütüphaneleri (Yapay Zeka Modeli İçin)
from tensorflow.keras.datasets import mnist  # MNIST veri setini indirmek için
from tensorflow.keras.models import Sequential  # Ardışık model yapısı
from tensorflow.keras.layers import Dense, Dropout, Input  # Katmanlar (Input katmanı eklendi)
from tensorflow.keras.optimizers import Adam  # Optimizasyon algoritması

# 2. VERİ SETİNİ YÜKLEME
# MNIST veri setini indirir ve eğitim/test olarak ayırır
(x_train, y_train), (x_test, y_test) = mnist.load_data() 

print(f"Orijinal x_train boyutu: {x_train.shape}")  # (60000, 28, 28)

# 3. GÖRÜNTÜ İŞLEME ÖRNEĞİ (GÖRSELLEŞTİRME)
# İlk resim üzerinde işlem adımlarını görelim
img = x_train[0]  
stages = {"Orijinal": img}

# Adım A: Histogram Eşitleme (Kontrast artırma)
eq = cv2.equalizeHist(img)
stages["Histogram Esitleme"] = eq

# Adım B: Gaussian Blur (Gürültü azaltma / Yumuşatma)
blur = cv2.GaussianBlur(eq, (5, 5), 0)
stages["Gaussian Blur"] = blur

# Adım C: Canny Edge Detection (Kenar Tespiti)
edges = cv2.Canny(blur, 50, 150)
stages["Canny Kenarlari"] = edges

# Bu işlem adımlarını ekrana çizdirme
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
axes = axes.flat
for ax, (title, im) in zip(axes, stages.items()):
    ax.imshow(im, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.suptitle("MNIST Görüntü İşleme Adımları")
plt.tight_layout()
print("\n--- DİKKAT: Eğitim sürecinin başlaması için açılan grafik penceresini KAPATMALISINIZ ---\n")
plt.show() # Bu pencere kapanmadan kod aşağıya devam etmez!

# 4. PREPROCESSING (ÖN İŞLEME) FONKSİYONU
def preprocess_image(img):
    """
    Her bir resim için sırasıyla:
    1. Histogram Eşitleme
    2. Gaussian Blur
    3. Canny Kenar Tespiti
    4. Flatten (Düzleştirme): 28x28 matrisi -> 784 elemanlı vektöre çevirme
    5. Normalizasyon: 0-255 aralığını 0-1 aralığına bölme
    """
    img_eq = cv2.equalizeHist(img) 
    img_blur = cv2.GaussianBlur(img_eq, (5, 5), 0)
    img_edges = cv2.Canny(img_blur, 50, 150)
    
    # Flatten işlemi ve Normalizasyon (0-1 arası float değer)
    features = img_edges.flatten() / 255.0 
    return features

# İşlem süresini kısaltmak için veri setini sınırlandıralım (İstersen artırabilirsin)
num_train = 10000 
num_test = 2000

print("Görüntüler işleniyor... (Bu işlem biraz zaman alabilir)")

# Eğitim verilerini işleme
X_train = np.array([preprocess_image(img) for img in x_train[:num_train]])
y_train_sub = y_train[:num_train]

# Test verilerini işleme
X_test = np.array([preprocess_image(img) for img in x_test[:num_test]])
y_test_sub = y_test[:num_test]

print(f"İşlenmiş X_train boyutu: {X_train.shape}") # (10000, 784) olmalı

# 5. YAPAY SİNİR AĞI (ANN) MODELİNİN OLUŞTURULMASI
model = Sequential([
    # Giriş Katmanı: 784 adet giriş nöronu (28x28 pikselden)
    Input(shape=(784,)), 
    
    # Gizli Katman 1: 128 nöron, ReLU aktivasyon fonksiyonu
    Dense(128, activation="relu"),
    
    # Dropout: Aşırı öğrenmeyi (overfitting) engellemek için %50 nöronu rastgele kapatır
    Dropout(0.5),
    
    # Gizli Katman 2: 64 nöron
    Dense(64, activation="relu"),
    
    # Çıkış Katmanı: 10 nöron (0-9 rakamları için), Softmax (olasılık dağılımı verir)
    Dense(10, activation="softmax")
])

# 6. MODELİN DERLENMESİ (COMPILE)
model.compile(
    optimizer=Adam(learning_rate=0.001), # Adam optimizasyon algoritması
    loss="sparse_categorical_crossentropy", # DÜZELTİLDİ: Hata fonksiyonu (Sınıflandırma için)
    metrics=["accuracy"] # Başarı metrikleri
)

# Model özetini tablo olarak göster
model.summary()

# 7. MODELİN EĞİTİLMESİ (TRAINING)
history = model.fit(
    X_train, y_train_sub,       # Eğitim verileri ve etiketleri
    validation_data=(X_test, y_test_sub), # Doğrulama (Test) verileri
    epochs=50,                  # Veri seti üzerinde kaç tur atılacağı
    batch_size=32,              # Her adımda kaç verinin işleneceği
    verbose=2                   # Konsol çıktısı detay seviyesi
)

# 8. MODEL PERFORMANSININ DEĞERLENDİRİLMESİ
test_loss, test_acc = model.evaluate(X_test, y_test_sub)
print(f"\nTest Kaybı (Loss): {test_loss:.4f}")
print(f"Test Doğruluğu (Accuracy): {test_acc:.4f}")

# 9. EĞİTİM GEÇMİŞİNİN GRAFİĞE DÖKÜLMESİ
plt.figure(figsize=(12, 5))

# Kayıp (Loss) Grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Eğitim Kaybı")
plt.plot(history.history["val_loss"], label="Doğrulama (Test) Kaybı")
plt.title("Loss (Kayıp) Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

# Doğruluk (Accuracy) Grafiği
plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Eğitim Doğruluğu")
plt.plot(history.history["val_accuracy"], label="Doğrulama (Test) Doğruluğu")
plt.title("Accuracy (Doğruluk) Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()