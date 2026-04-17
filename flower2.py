# =========================================
# Flower Classification using Custom CNN
# =========================================

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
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
    rotation_range=20,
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
# STEP 3: Build Custom CNN Model
# =========================================
model = models.Sequential()

# Layer 1
model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)))
model.add(layers.MaxPooling2D((2,2)))

# Layer 2
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

# Layer 3
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

# Layer 4
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

# Flatten
model.add(layers.Flatten())

# Fully Connected Layers
model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dropout(0.5))

# Output Layer
model.add(layers.Dense(7, activation='softmax'))

# =========================================
# STEP 4: Compile Model
# =========================================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================
# STEP 5: Train Model
# =========================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15
)

# =========================================
# STEP 6: Evaluate Model
# =========================================
loss, accuracy = model.evaluate(val_data)
print(f"\nValidation Accuracy: {accuracy:.2f}")

# =========================================
# STEP 7: Plot Accuracy Graph
# =========================================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Custom CNN Accuracy')
plt.show()

# =========================================
# STEP 8: Save Model
# =========================================
model.save("flower_cnn_model.h5")
print("Model saved successfully!")

# =========================================
# STEP 9: Predict New Image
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