# ================================
# Flower Classification using VGG16
# ================================

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import os

# ================================
# STEP 1: Dataset Path
# ================================
# Change this to your dataset folder path
data_dir = r"F:\bhargavi\flowers"

# ================================
# STEP 2: Data Preprocessing
# ================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# ================================
# STEP 3: Load VGG16 Model
# ================================
base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

# ================================
# STEP 4: Build Model
# ================================
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')  # 7 classes
])

# ================================
# STEP 5: Compile Model
# ================================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================================
# STEP 6: Train Model
# ================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# ================================
# STEP 7: Evaluate Model
# ================================
loss, accuracy = model.evaluate(val_data)
print(f"\nValidation Accuracy: {accuracy:.2f}")

# ================================
# STEP 8: Plot Accuracy Graph
# ================================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy')
plt.show()

# ================================
# STEP 9: Save Model
# ================================
model.save("flower_vgg16_model.h5")
print("Model saved successfully!")

# ================================
# STEP 10: Test with New Image
# ================================
from tensorflow.keras.preprocessing import image

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_names = list(train_data.class_indices.keys())

    predicted_class = class_names[np.argmax(prediction)]
    print(f"Predicted Flower: {predicted_class}")

# Example usage:
# predict_image("test.jpg")