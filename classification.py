import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input 


#settings
DATA_DIR= "Dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10


#SPLIT DATASET into traind and validation sets
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

#taking classes
class_names = train_ds.class_names
print(f"Class names: {class_names}")

#loading data
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)


#data aug
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1) ,])


#load mobilenet model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False


#new modal
inputs = keras.Input(shape=(224, 224, 3))
x=data_augmentation(inputs)
x=preprocess_input(x)
x=base_model(x, training=False)
x=layers.GlobalAveragePooling2D()(x)
x=layers.Dropout(0.2)(x)

outputs = layers.Dense(len(class_names), activation='softmax')(x)
model = keras.Model(inputs, outputs)

#compile
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

#training the model
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

#prediction
loss,accuracy = model.evaluate(val_ds)
print(f"Validation Loss: {loss}, Validation Accuracy: {accuracy}")
model.save("classifier.keras")
