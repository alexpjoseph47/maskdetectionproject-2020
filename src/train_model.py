import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import numpy as np

# -----------------------
# DATASET LOADING
# -----------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train = datagen.flow_from_directory(
    "dataset/",
    target_size=(224,224),
    batch_size=32,
    subset='training',
    class_mode='categorical'
)

val = datagen.flow_from_directory(
    "dataset/",
    target_size=(224,224),
    batch_size=32,
    subset='validation',
    class_mode='categorical'
)

# -----------------------
# MODEL ARCHITECTURE
# -----------------------
model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(2, activation='softmax')
])

# -----------------------
# COMPILATION
# -----------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------
# TRAINING
# -----------------------
history = model.fit(
    train,
    epochs=10,
    validation_data=val
)

# -----------------------
# SAVE MODEL
# -----------------------
model.save("mask_model.h5")
print("Model saved as mask_model.h5")
