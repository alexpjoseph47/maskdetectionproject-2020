import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
import numpy as np

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val = datagen.flow_from_directory(
    "dataset/",
    target_size=(224,224),
    batch_size=32,
    subset='validation',
    class_mode='categorical',
    shuffle=False
)

model = tf.keras.models.load_model("mask_model.h5")

pred = model.predict(val)
y_pred = np.argmax(pred, axis=1)

print(classification_report(val.classes, y_pred, target_names=['Mask','No Mask']))
