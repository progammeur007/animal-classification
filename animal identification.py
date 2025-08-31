

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input  # CRITICAL!
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Data parameters
DATA_DIR = 'dataset/'
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32  # Increased batch size
NUM_CLASSES = 15

# CORRECTED: Use ResNet50-specific preprocessing
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,  # CRITICAL: ResNet50 preprocessing
    validation_split=0.2,
    rotation_range=20,         # Reduced augmentation
    width_shift_range=0.2,     
    height_shift_range=0.2,    
    shear_range=0.2,          
    zoom_range=0.2,           
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,  # CRITICAL: Same preprocessing
    validation_split=0.2
)

# Create generators
train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# IMPROVED MODEL ARCHITECTURE
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
)

base_model.trainable = False  # Freeze base model

# BETTER CLASSIFIER HEAD
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),           # Add batch norm
    Dense(512, activation='relu'),  # Larger dense layer
    Dropout(0.5),
    Dense(256, activation='relu'),  # Additional layer
    Dropout(0.3),
    Dense(128, activation='relu'),  # Third dense layer
    Dropout(0.2),
    Dense(NUM_CLASSES, activation='softmax')
])

# HIGHER LEARNING RATE
model.compile(
    optimizer=Adam(learning_rate=0.001),  # 10x higher than before
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# IMPROVED CALLBACKS
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
]

# TRAINING
print("=== CORRECTED TRANSFER LEARNING ===")
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)
