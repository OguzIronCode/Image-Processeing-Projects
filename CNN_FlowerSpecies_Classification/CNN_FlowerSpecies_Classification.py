# Import Libraries
from tensorflow_datasets import load
from tensorflow.data import AUTOTUNE # Dataset Optimization
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    
    Conv2D, # 2D convolutional layer .
    MaxPooling2D, # max pooling layer .
    Flatten, # Converting multidimensional data into one-dimensional form
    Dense, # Fully connected layer 
    Dropout, # Randomly shutting down neurons and preventing overfitting                                                                    
                                     )

from tensorflow.keras.optimizers import Adam # Optimizer
from tensorflow.keras.callbacks import (
    
    EarlyStopping, # Early Stopping Process
    ReduceLROnPlateau, # Slowing down the learning pace
    ModelCheckpoint # Model saving
)

import tensorflow as tf
import matplotlib.pyplot as plt


# Load Dataset
 
(ds_train, ds_val), ds_info = load(
    "tf_flowers", # Dataset Name
    split=["train[:80%]", "train[80%:]"], # 80% of the budget is for train, 20% of the budget is for test
    as_supervised=True, # The presence of a visual label pair in the data set
    with_info=True # Get information about data set
)

print(ds_info.features) # Print information about the data set
print("Number of classes :",ds_info.features['label'].num_classes)



# Sample Data Visualization
# Randomly selecting 3 photos and labels from the training set

fig=plt.figure(figsize=(10,5))
for i,(image,label) in enumerate(ds_train.take(3)):
    ax=fig.add_subplot(1,3,i+1) # 1 line , 3 row , i+1 st image
    ax.imshow(image.numpy().astype("uint8")) # Image visualization
    ax.set_title(f"Etiket: {label.numpy()}") # Print the label as a header
    ax.axis("off") # axis closure
    
plt.tight_layout()
#plt.show() 
# Data Augmentation + Preprocessing

IMG_SIZE=(180,180) 

def preprocess_train(image,label):
    
    '''
    resize, random flip, brightness, crop
    normalize
   
    '''
    tf.image.resize(image,IMG_SIZE) # Scaling
    image=tf.image.random_flip_left_right(image) # Rotate the image horizontally at random
    image=tf.image.random_brightness(image,max_delta=0.1) # Random brightness 
    image=tf.image.random_contrast(image,lower=0.9,upper=1.2) # Random contrast
    image=tf.image.random_crop(image,size=(140,140,3)) # Random crop (3 = RGB (colorful))
    image=tf.image.resize(image,IMG_SIZE)
    image=tf.cast(image,tf.float32)/255.0 # Normalization(0-1)
    
    return image,label

def preprocess_val(image,label):
    
    '''
    resize,normalize
   
    '''
    image=tf.image.resize(image,IMG_SIZE)
    image=tf.cast(image,tf.float32)/255.0 # Normalization(0-1)
    
    return image,label

# Prepare The Data Set

ds_train=(
    
    ds_train
    .map(preprocess_train,num_parallel_calls=AUTOTUNE) # Preprocessing and Augmentation
    .shuffle(buffer_size=1000) # Suffle
    .batch(32) # Batch size
    .prefetch(AUTOTUNE) #  Prepare the data set in advance
    
)

ds_val=(
    
    ds_val
    .map(preprocess_val,num_parallel_calls=AUTOTUNE) # Preprocessing and Augmentation
    .batch(32) # Batch size
    .prefetch(AUTOTUNE) #  Prepare the data set in advance

)


# Creating a CNN Model

model=Sequential([
    
    
    # Feature Extraction Layers
    
    Conv2D(32,(3,3),activation="relu", input_shape=(*IMG_SIZE,3)), # 32 filter count, 3x3 carnel, relu activation, 3 channel (RGB)
    MaxPooling2D((2,2)), # 2x2 max pooling
    
    Conv2D(64,(3,3),activation="relu"), # 64 filter, 3x3 carnel , relu activation
    MaxPooling2D((2,2)), # 2x2 max pooling
    
    Conv2D(128,(3,3),activation="relu"), # 128 filter, 3x3 carnel, relu activation
    MaxPooling2D((2,2)), # 2x2 max pooling
    
    # Classification Layers
    Flatten(), # Converting multidimensional data to a vector
    Dense(128, activation ="relu"),
    Dropout(0.5), # to prevent overfitting
    Dense(ds_info.features["label"].num_classes,activation="softmax") # Output layer softmax activation
    
])

# Callbacks

callbacks=[
    
    # If the validation loss does not improve over 3 epochs , stop training and load the best weights 
    
    EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True),

    # If val_loss does not improve over 2 epochs, reduce the learning rate by a factor of 0.2
    ReduceLROnPlateau(monitor="val_loss",factor=0.2,patience=2,verbose=1,min_lr=1e-9), # Reducing the learning rate 

    # Model Checkpoint saving
    # At the end of each epoch, if the model is better , it is saved
    ModelCheckpoint("best_model.h5",save_best_only=True) # Best model saving
    
]

# Compile

model.compile(
    
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print(model.summary())

# Training

history =model.fit(
    
    ds_train,
    validation_data=ds_val,
    epochs=10,
    callbacks=callbacks,
    verbose=1,
)

# Model Evaluation

plt.figure(figsize=(12,5))

# Accuracy chart 

plt.subplot(1,2,1)
plt.plot(history.history["accuracy"],label="Eğitim Doğruluğu")
plt.plot(history.history["val_accuracy"],label="Validasyon Doğruluğu")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()

# loss plot

plt.subplot(1,2,2)
plt.plot(history.history["loss"],label="Eğitim Kaybi")
plt.plot(history.history["val_loss"],label="Validasyon Kaybi")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()

plt.tight_layout()