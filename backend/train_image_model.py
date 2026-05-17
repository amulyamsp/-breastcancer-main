import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# ---------------- DATASET PATH ----------------
DATASET_PATH = "dataset"

# ---------------- IMAGE AUGMENTATION ----------------
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

# ---------------- TRAIN DATA ----------------
train = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

# ---------------- VALIDATION DATA ----------------
val = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# ---------------- PRETRAINED MODEL ----------------
base_model = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze pretrained layers
base_model.trainable = False

# ---------------- CUSTOM HEAD ----------------
x = base_model.output

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(128, activation='relu')(x)

x = layers.Dropout(0.5)(x)

output = layers.Dense(1, activation='sigmoid')(x)

# Final model
model = models.Model(
    inputs=base_model.input,
    outputs=output
)

# ---------------- COMPILE MODEL ----------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------- EARLY STOPPING ----------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ---------------- TRAIN MODEL ----------------
history = model.fit(
    train,
    validation_data=val,
    epochs=10,
    callbacks=[early_stop]
)

# ---------------- SAVE MODEL ----------------
model.save("image_model.keras")

print("\n✅ MODEL TRAINED & SAVED")

# ---------------- FINAL RESULTS ----------------
print("\n----- FINAL RESULTS -----")

train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]

train_loss = history.history['loss'][-1]
val_loss = history.history['val_loss'][-1]

print("Training Accuracy:",
      round(train_acc * 100, 2), "%")

print("Validation Accuracy:",
      round(val_acc * 100, 2), "%")

print("Training Loss:",
      round(train_loss, 4))

print("Validation Loss:",
      round(val_loss, 4))

# ---------------- OVERFITTING CHECK ----------------
gap = train_acc - val_acc

print("\n----- OVERFITTING ANALYSIS -----")

if gap > 0.15:
    print("⚠ Model is OVERFITTING")

elif gap > 0.08:
    print("⚠ Slight overfitting detected")

else:
    print("✅ Model is GENERALIZING WELL")

# ---------------- ACCURACY GRAPH ----------------
plt.plot(history.history['accuracy'])

plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')

plt.ylabel('Accuracy')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# ---------------- LOSS GRAPH ----------------
plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title('Model Loss')

plt.ylabel('Loss')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()