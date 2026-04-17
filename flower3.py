# =========================================
# Flower Classification using MobileNetV2
# =========================================

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# =========================================
# STEP 1: Dataset Path
# =========================================
data_dir = r"F:\bhargavi\flowers"

# =========================================
# STEP 2: Data Preprocessing + Augmentation
# =========================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True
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

# =========================================
# STEP 3: Load MobileNetV2
# =========================================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

# =========================================
# STEP 4: Add Custom Layers
# =========================================
x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(7, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=output)

# =========================================
# STEP 5: Compile Model
# =========================================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================
# STEP 6: Train Model
# =========================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# =========================================
# STEP 7: Fine-Tuning (IMPORTANT 🔥)
# =========================================
# Unfreeze last few layers
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# =========================================
# STEP 8: Evaluate Model
# =========================================
loss, accuracy = model.evaluate(val_data)
print(f"\nValidation Accuracy: {accuracy:.2f}")

# =========================================
# STEP 9: Plot Graph
# =========================================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('MobileNetV2 Accuracy')
plt.show()

# =========================================
# STEP 10: Save Model
# =========================================
model.save("flower_mobilenet_model.h5")
print("Model saved successfully!")

# =========================================
# STEP 11: Prediction Function
# =========================================
from tensorflow.keras.preprocessing import image

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_names = list(train_data.class_indices.keys())

    predicted_class = class_names[np.argmax(prediction)]
    print(f"Predicted Flower: {predicted_class}")

# Example:
# predict_image("test.jpg")