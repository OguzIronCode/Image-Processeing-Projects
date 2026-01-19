'''

MNIST veri setiniz kullanacağız :

 rakamlardan oluşuyor (0-9) toplamda 10 sinif var
 28x28 piksel boyutunda  resimler
 grayscale(siyah-beyaz) resimler
 60 000 eğitim , 10 000 test verisi
 
 amaç :ann ile bbu resimleri tanimlamak ya da siniflandirmak

Image processing :

histogram esitleme : kontrasti iyilestiri
gaussian blur : gurultu azaltma
canny edge detection : kenar tespiti

ANN(Artificial Neural Network) ile MNIST veri setini siniflandirma

Libraries :

tensorflow : keras ile ANN modeli olusturma ve eğitim
matplotlib : resimleri görselleştirme
cv2 : opencv image processing

'''
# import libraries
import cv2 
import numpy as np # sayısal islemler icin
import matplotlib.pyplot as plt # gorsellestirme icin

from tensorflow.keras.datasets import mnist # MNIST veri seti
from tensorflow.keras.models import Sequential # ANN model için
from tensorflow.keras.layers import Dense, Dropout # ANN katmanları için
from tensorflow.keras.optimizers import Adam # Optimizer


print("ANN")

# load MNIST dataset


(x_train,y_train),(x_test,y_test)=mnist.load_data()
print(f"x_train shape :{x_train.shape}")
print(f"y_train shape :{y_train.shape}")


'''
x_train shape :(60000, 28, 28)
y_train shape :(60000,)

'''

# image preprocessing

img=x_train[5] # ilk resmi al
stages = {"orijinal":img}

# histogram esitleme

eq = cv2.equalizeHist(img) # histogram esitleme
stages["Histogram Esitleme"]=eq

# guassian blur : gurultuyu azaltma

blur =cv2.GaussianBlur(eq,(5,5),0)
stages ["gaussian blur"] =blur

# canny ile kenar tespiti

edges=cv2.Canny(blur,50,150) # Kenar Tespiti (150'nin üzerinde ise kenar olarak kabul edilir)
stages["canny kenarları"]=edges

# gorsellestirme

fig, axes=plt.subplots(2,2,figsize=(6,6))
axes= axes.flat
for ax, (title, im) in zip(axes,stages.items()):
    ax.imshow(im, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
    
plt.suptitle("MNOST Image processing stages")
plt.tight_layout
#plt.show()

# Preprocessing Fonksiyonu

def preprocess_image(img):
    
    '''
    Histogram esitleme
    Guassian blur
    Canny ile kenar tespiti
    Flattering : 28x28 boyutundan 784 boyutuna çevirme
    normalizasyon : 0-255 arasından 0-1 arasına cevirme

    '''
    
    img_eq=cv2.equalizeHist(img) # histogram esitleme
    img_blur=cv2.GaussianBlur(img_eq,(5,5),0) # guassian blur
    img_edges=cv2.Canny(img_blur,50,150) # canny kenar tespiti
    features=img_edges.flatten()/255.0 # flattering 28x28 boyutundan 784 boyutuna cevirme
    return features



x_train=np.array([preprocess_image(img) for img in x_train])
y_train_sub=y_train

x_test=np.array([preprocess_image(img) for img in x_test])
y_test_sub=y_test

# ann model creation

model=Sequential([
    
    Dense(128,activation="relu",input_shape=(784,)), # ilk katman 128 nöron 28x28 = 784 boyutunda
    Dropout(0.5), # %50 Dropout overfittin'i engellemek için
    Dense(64, activation ="relu"), # ikinci katman 64 nöron
    Dense(10,activation="softmax") # cikis katmanı , 10 nöron (0-9 rakamları için)
]
)   

# compile model

model.compile(
    
    optimizer =Adam(learning_rate=0.001), # optimizer
    loss="sparse_categorical_crossentropy", # kayip fonksiyonu
    metrics=["accuracy"] # metrikler
)

print(model.summary())

# ann model training

history=model.fit(
    
    x_train,y_train_sub,
    validation_data=(x_test,y_test_sub),
    epochs=50 ,
    batch_size=32,
    verbose=2
)

# evaluate model performance


test_loss, test_acc= model.evaluate(x_test,y_test_sub)
print(f"Test loss :{test_loss:.4f}, Test accuracy: {test_acc:.4f}")


# plot training history

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history["loss"],label="Training Loss")
plt.plot(history.history["val_loss"],label="Validation Loss")
plt.title("Loss")
plt.xlabel("Epoches")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"],label="Validation Accuracy")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()