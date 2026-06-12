# ==============================================
#  IMPORTING LIBRARIES
# ==============================================

import os  # For handling file and directory paths
os.add_dll_directory(r'C:\Users\rajar\OneDrive\Desktop\IntelliPulmo Ai\.venv')  # Adds DLL directory for TensorFlow (needed in some Windows setups)

import tensorflow as tf  # Main deep learning framework
import numpy as np  # For numerical computations
import matplotlib.pyplot as plt  # For plotting graphs
import seaborn as sns  # For advanced statistical plots

# Keras tools for image preprocessing and model building
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# For model evaluation metrics
from sklearn.metrics import classification_report, confusion_matrix


# ==============================================
#  CONFIGURATION SECTION
# ==============================================

BASE_DIR = os.getcwd()  # Get the current working directory
DATA_DIR = os.path.join(BASE_DIR, "data")  # Path to the main data folder
TRAIN_DIR = os.path.join(DATA_DIR, "train")  # Path to the training dataset
VAL_DIR = os.path.join(DATA_DIR, "val")  # Path to the validation dataset

IMG_SIZE = (224, 224)  # Image size to resize all images to (VGG16 expects 224x224)
BATCH_SIZE = 8  # Number of images processed in one batch during training
EPOCHS = 10  # Total number of training iterations over the dataset
MODEL_PATH = os.path.join(BASE_DIR, "final_model.keras")  # File path where best model will be saved


# ==============================================
#  DATA AUGMENTATION
# ==============================================

# Create an ImageDataGenerator for training data (includes augmentations)
train_datagen = ImageDataGenerator(
    rescale=1.0/255,        # Normalize pixel values from [0,255] → [0,1]
    rotation_range=20,      # Randomly rotate images by up to 20 degrees
    zoom_range=0.2,         # Randomly zoom in/out by 20%
    shear_range=0.2,        # Randomly shear (tilt) the images
    horizontal_flip=True,   # Randomly flip images horizontally
    fill_mode='nearest'     # Fill empty pixels after rotation/shift
)

# Create an ImageDataGenerator for validation data (no augmentations, just rescaling)
val_datagen = ImageDataGenerator(rescale=1.0/255)

# Create a generator that loads and augments training images in batches
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,                # Path to training folder
    target_size=IMG_SIZE,     # Resize all images to 224x224
    batch_size=BATCH_SIZE,    # Number of images per batch
    class_mode='categorical'  # Use one-hot encoding for labels (for multi-class classification)
)
print("\nClass Indices:", train_gen.class_indices)  # Print the mapping of class names to indices

# Create a generator for validation images (no shuffling for proper evaluation)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR,                  # Path to validation folder
    target_size=IMG_SIZE,     # Resize validation images to 224x224
    batch_size=BATCH_SIZE,    # Number of validation images per batch
    class_mode='categorical', # Same one-hot encoding as training
    shuffle=False             # Keep order fixed so predictions match labels
)


# ==============================================
#  MODEL CREATION (Transfer Learning using VGG16)
# ==============================================

# Load the VGG16 pre-trained model without the top dense layers
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze all layers of the pre-trained base model so they are not retrained
for layer in base_model.layers:
    layer.trainable = False

# Build a new model by stacking layers on top of the base model
model = Sequential([
    base_model,                   # Pretrained feature extractor
    Flatten(),                    # Convert 3D feature maps to 1D vector
    Dense(256, activation='relu'),# Fully connected layer with 256 neurons
    Dropout(0.5),                 # Drop 50% of neurons to prevent overfitting
    Dense(7, activation='softmax')# Output layer with 3 classes (change if your dataset has different number)
])

# Compile the model with optimizer, loss function, and metrics
model.compile(
    optimizer=Adam(learning_rate=0.0001),  # Adam optimizer with low learning rate
    loss='categorical_crossentropy',        # Suitable for multi-class classification
    metrics=['accuracy']                    # Track accuracy during training
)


# ==============================================
#  CALLBACKS (Automatic training control)
# ==============================================

# Stop training early if validation loss stops improving for 3 epochs
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# Save the model only when validation accuracy improves
checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True)


# ==============================================
#  MODEL TRAINING
# ==============================================

history = model.fit(
    train_gen,                 # Training data generator
    validation_data=val_gen,   # Validation data generator
    epochs=EPOCHS,             # Number of epochs
    callbacks=[early_stop, checkpoint]  # Include early stopping and model checkpoint
)


# ==============================================
#  MODEL EVALUATION
# ==============================================

# Evaluate model on the validation set
val_loss, val_acc = model.evaluate(val_gen)

# Print validation accuracy in percentage format
print(f"\n✅ Validation Accuracy: {val_acc * 100:.2f}%")


# ==============================================
#  SAVE MODEL SUMMARY TO FILE
# ==============================================

# Save model summary (architecture and parameter counts) into a text file
with open("model_summary.txt", "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda x: f.write(x + "\n"))


# ==============================================
#  PREDICTIONS AND CLASSIFICATION REPORT
# ==============================================

# Generate predictions on the validation set
Y_pred = model.predict(val_gen)

# Get the index of the highest probability for each prediction (predicted class)
y_pred = np.argmax(Y_pred, axis=1)

# Get the actual true class indices from validation generator
true_classes = val_gen.classes

# Get the mapping of class indices to class names (dictionary keys)
class_labels = list(val_gen.class_indices.keys())

# Generate a classification report (precision, recall, F1-score)
report = classification_report(true_classes, y_pred, target_names=class_labels)

# Generate confusion matrix (shows actual vs predicted counts)
cm = confusion_matrix(true_classes, y_pred)

# Save the classification report into a text file
with open("evaluation_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

# Print the report on console
print("\n📊 Classification Report:\n", report)


# ==============================================
#  CONFUSION MATRIX VISUALIZATION
# ==============================================

plt.figure(figsize=(6, 5))  # Set the size of the figure
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  # Create heatmap with annotations
            xticklabels=class_labels, yticklabels=class_labels)  # Label axes with class names
plt.title('Confusion Matrix')  # Set the title of the plot
plt.xlabel('Predicted')         # Label X-axis as predicted
plt.ylabel('Actual')            # Label Y-axis as actual
plt.tight_layout()              # Adjust layout for better fit
plt.savefig('confusion_matrix.png')  # Save the plot as a PNG file
plt.show()                      # Display the confusion matrix plot


# ==============================================
#  FINAL OUTPUT MESSAGE
# ==============================================

print("\n🎯 Model training complete. Model saved as:", MODEL_PATH)
