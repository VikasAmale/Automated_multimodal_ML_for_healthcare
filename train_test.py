# train_and_test_advanced.py (Final Corrected Version)

import os
import glob
import json
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, EfficientNetV2B0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# --- (Code from Section 0 and 1 is unchanged) ---
print(f"TensorFlow Version: {tf.__version__}")
print("\n[INFO] Setting up configuration...")
METADATA_PATH = 'data/metadata.csv'
IMAGE_DIR = 'data/images/'
CIFAR_DIR = 'data/cifar10_not_skin/images/'
OUTPUT_DIR = 'output/'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CIFAR_DIR, exist_ok=True)
VALIDATOR_IMG_SIZE = (128, 128)
CLASSIFIER_IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATOR_EPOCHS = 5
CLASSIFIER_EPOCHS = 100
print("\n[INFO] Loading and analyzing skin lesion data...")
try:
    df = pd.read_csv(METADATA_PATH)
except FileNotFoundError:
    print(f"[ERROR] Metadata file not found at '{METADATA_PATH}'.")
    exit()
df['path'] = df['img_id'].apply(lambda x: os.path.join(IMAGE_DIR, x))
lesion_type_map = {
    'NEV': 'Melanocytic nevi', 'MEL': 'Melanoma', 'BCC': 'Basal cell carcinoma',
    'ACK': 'Actinic keratoses', 'BKL': 'Benign keratosis-like lesions',
    'DF': 'Dermatofibroma', 'VASC': 'Vascular lesions'
}
df['cell_type'] = df['diagnostic'].map(lesion_type_map)
initial_rows = len(df)
df.dropna(subset=['cell_type'], inplace=True)
final_rows = len(df)
if initial_rows > final_rows:
    print(f"[INFO] Data Cleaning: Removed {initial_rows - final_rows} rows with unmappable diagnostic types.")
df['cell_type_idx'] = pd.Categorical(df['cell_type']).codes
NUM_CLASSES = len(df['cell_type'].unique())
print(f"Successfully loaded and cleaned {len(df)} records.")
print(f"Found {NUM_CLASSES} unique diagnostic classes to train on.")
print("The classes are:", df['cell_type'].unique())
plt.figure(figsize=(12, 6))
sns.countplot(y=df['cell_type'])
plt.title('Distribution of Skin Lesion Classes')
plt.xlabel('Count')
plt.ylabel('Diagnosis')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
print(f"Saved class distribution plot to '{OUTPUT_DIR}class_distribution.png'")
# --- (End of unchanged code) ---

# --- 2. VALIDATOR MODEL (Skin vs. Not-Skin) ---
# This entire section is correct and does not need to be re-run if validator_model.h5 exists.
# We will leave it here for completeness.
if not os.path.exists('validator_model.h5'):
    print("\n[PHASE 1] Building and Training the Validator Model...")
    validator_skin_df = df[['path']].copy()
    validator_skin_df.rename(columns={'path': 'filepath'}, inplace=True)
    validator_skin_df['label'] = 'skin'
    if not os.listdir(CIFAR_DIR):
        print("[INFO] CIFAR-10 directory is empty. Saving images to disk...")
        (x_train_cifar, _), _ = tf.keras.datasets.cifar10.load_data()
        for i, img in enumerate(x_train_cifar):
            tf.keras.preprocessing.image.save_img(os.path.join(CIFAR_DIR, f'cifar_{i}.png'), img)
    cifar_paths = glob.glob(os.path.join(CIFAR_DIR, '*.png'))
    validator_not_skin_df = pd.DataFrame({'filepath': cifar_paths, 'label': 'not_skin'})
    validator_df = pd.concat([validator_skin_df, validator_not_skin_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    train_val_df, test_val_df = train_test_split(validator_df, test_size=0.2, random_state=42)
    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    train_generator_val = val_datagen.flow_from_dataframe(
        dataframe=train_val_df, x_col='filepath', y_col='label',
        target_size=VALIDATOR_IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', subset='training'
    )
    validation_generator_val = val_datagen.flow_from_dataframe(
        dataframe=train_val_df, x_col='filepath', y_col='label',
        target_size=VALIDATOR_IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', subset='validation'
    )
    base_model_val = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*VALIDATOR_IMG_SIZE, 3))
    base_model_val.trainable = False
    x = base_model_val.output
    x = GlobalAveragePooling2D()(x)
    predictions = Dense(1, activation='sigmoid')(x)
    validator_model = Model(inputs=base_model_val.input, outputs=predictions)
    validator_model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    print("\n[INFO] Training the Validator Model...")
    validator_model.fit(train_generator_val, validation_data=validation_generator_val, epochs=VALIDATOR_EPOCHS)
    validator_model.save('validator_model.h5')
    print("\n[SUCCESS] Validator model trained and saved as validator_model.h5")
else:
    print("\n[INFO] 'validator_model.h5' already exists. Skipping validator training.")


# --- 3. CLASSIFIER MODEL (Specific Lesion Type) ---
print("\n[PHASE 2] Building and Training the Advanced Classifier Model...")
classifier_df = df[['path', 'cell_type']].copy()
train_cls_df, test_cls_df = train_test_split(
    classifier_df, test_size=0.2, random_state=42, stratify=classifier_df['cell_type']
)
train_datagen_cls = ImageDataGenerator(
    rescale=1./255, rotation_range=40, width_shift_range=0.2, height_shift_range=0.2,
    shear_range=0.2, zoom_range=0.2, horizontal_flip=True, fill_mode='nearest', validation_split=0.2
)
train_generator_cls = train_datagen_cls.flow_from_dataframe(
    dataframe=train_cls_df, x_col='path', y_col='cell_type',
    target_size=CLASSIFIER_IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='training'
)
validation_generator_cls = train_datagen_cls.flow_from_dataframe(
    dataframe=train_cls_df, x_col='path', y_col='cell_type',
    target_size=CLASSIFIER_IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation'
)

# --- [THE FIX - PART 1] ---
# Get the class names in the correct order from the generator
# and save them to a file for the app to use.
class_indices = train_generator_cls.class_indices
class_names = list(class_indices.keys())
with open('class_names.json', 'w') as f:
    json.dump(class_names, f)
print(f"\n[SUCCESS] Saved class names to class_names.json: {class_names}")
# --- [END OF FIX - PART 1] ---


print("[INFO] Calculating class weights...")
class_weights = class_weight.compute_class_weight(
    'balanced', classes=np.unique(train_generator_cls.classes), y=train_generator_cls.classes
)
class_weights_dict = dict(enumerate(class_weights))
print("Calculated Class Weights:", class_weights_dict)

base_model_cls = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=(*CLASSIFIER_IMG_SIZE, 3))
base_model_cls.trainable = True
x = base_model_cls.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
predictions_cls = Dense(NUM_CLASSES, activation='softmax')(x)
classifier_model = Model(inputs=base_model_cls.input, outputs=predictions_cls)
classifier_model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6, verbose=1)
model_checkpoint = ModelCheckpoint(filepath='classifier_model_best.h5', monitor='val_loss', save_best_only=True, verbose=1)
print("\n[INFO] Training the Classifier Model...")
history_cls = classifier_model.fit(
    train_generator_cls, validation_data=validation_generator_cls,
    epochs=CLASSIFIER_EPOCHS, callbacks=[early_stopping, reduce_lr, model_checkpoint],
    class_weight=class_weights_dict
)
classifier_model.save('classifier_model.h5')
print("\n[SUCCESS] Classifier model trained and saved.")


# --- (Code from Section 4 and 5 is unchanged) ---
print("\n[INFO] Plotting and saving training history...")
def plot_history(history, model_name):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training acc')
    plt.plot(epochs, val_acc, 'ro-', label='Validation acc')
    plt.title('Training and validation accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation loss')
    plt.title('Training and validation loss')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{model_name}_training_history.png'))
plot_history(history_cls, 'classifier')
print("\n[PHASE 3] Evaluating the Classifier Model...")
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_cls_df, x_col='path', y_col='cell_type',
    target_size=CLASSIFIER_IMG_SIZE, batch_size=1, shuffle=False, class_mode='categorical'
)
predictions = classifier_model.predict(test_generator, steps=len(test_generator), verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes
class_labels = list(test_generator.class_indices.keys())
print("\n--- Classification Report ---")
report = classification_report(true_classes, predicted_classes, target_names=class_labels)
print(report)
with open(os.path.join(OUTPUT_DIR, 'classification_report.txt'), 'w') as f: f.write(report)
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_labels, yticklabels=class_labels, cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
print("\n--- SCRIPT FINISHED ---")