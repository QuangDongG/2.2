"""
Speech Emotion Recognition - Model Training
Bước 3: Xây dựng và huấn luyện mô hình CNN
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import json


class CNNModel:
    """CNN Model for Speech Emotion Recognition"""

    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None

    def build_model_v1(self):
        """Basic CNN Architecture"""
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),

            # Reshape for CNN
            layers.Reshape((*self.input_shape, 1)),

            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def build_model_v2(self):
        """Advanced CNN Architecture with residual connections"""
        inputs = layers.Input(shape=self.input_shape)

        # Reshape
        x = layers.Reshape((*self.input_shape, 1))(inputs)

        # Conv Block 1
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        # Conv Block 2
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        # Conv Block 3
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.4)(x)

        # Global Average Pooling
        x = layers.GlobalAveragePooling2D()(x)

        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)

        # Output
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        self.model = models.Model(inputs=inputs, outputs=outputs)
        return self.model

    def compile_model(self, learning_rate=0.001):
        """Compile model"""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train, y_train, X_val, y_val,
              epochs=100, batch_size=32, class_weights=None):
        """Train model"""

        # Callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )

        model_checkpoint = callbacks.ModelCheckpoint(
            'models/best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )

        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=[early_stop, reduce_lr, model_checkpoint],
            verbose=1
        )

        return self.history

    def plot_history(self, save_path='results/training_history.png'):
        """Plot training history"""
        if self.history is None:
            print("Chưa có history để plot!")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Train Accuracy')
        axes[0].plot(self.history.history['val_accuracy'],
                     label='Val Accuracy')
        axes[0].set_title('Model Accuracy', fontsize=14)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss
        axes[1].plot(self.history.history['loss'], label='Train Loss')
        axes[1].plot(self.history.history['val_loss'], label='Val Loss')
        axes[1].set_title('Model Loss', fontsize=14)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Đã lưu training history: {save_path}")


def load_data():
    """Load processed data"""
    data_dir = Path('data/processed')

    X = np.load(data_dir / 'mel_spectrograms.npy')
    y = np.load(data_dir / 'labels.npy')

    return X, y


def prepare_data(X, y, test_size=0.2, val_size=0.1):
    """Chuẩn bị data cho training"""

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Convert to categorical
    num_classes = len(np.unique(y_encoded))
    y_categorical = keras.utils.to_categorical(y_encoded, num_classes)

    # Split train-test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=test_size, random_state=42, stratify=y_encoded
    )

    # Split train-validation
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_ratio, random_state=42
    )

    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {le.classes_}")

    return X_train, X_val, X_test, y_train, y_val, y_test, le


def compute_weights(y):
    """Compute class weights để xử lý imbalanced data"""
    y_int = np.argmax(y, axis=1)
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_int),
        y=y_int
    )
    return dict(enumerate(class_weights))


def main():
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - MODEL TRAINING")
    print("="*60)

    # Check GPU
    print(f"\nGPU available: {tf.config.list_physical_devices('GPU')}")

    # Create directories
    Path('models').mkdir(exist_ok=True)
    Path('results').mkdir(exist_ok=True)

    # Load data
    print("\n1. Loading data...")
    X, y = load_data()

    # Prepare data
    print("\n2. Preparing data...")
    X_train, X_val, X_test, y_train, y_val, y_test, le = prepare_data(X, y)

    # Save label encoder
    np.save('models/label_encoder_classes.npy', le.classes_)

    # Compute class weights
    print("\n3. Computing class weights...")
    class_weights = compute_weights(y_train)
    print(f"Class weights: {class_weights}")

    # Build model
    print("\n4. Building CNN model...")
    input_shape = X_train.shape[1:]  # (n_mels, time_steps)
    num_classes = y_train.shape[1]

    cnn = CNNModel(input_shape, num_classes)

    # Choose architecture
    print("\nChọn architecture:")
    print("1. Basic CNN (nhanh hơn)")
    print("2. Advanced CNN (chính xác hơn)")
    choice = input("Nhập lựa chọn (1/2) [default=2]: ").strip() or "2"

    if choice == "1":
        model = cnn.build_model_v1()
    else:
        model = cnn.build_model_v2()

    # Compile
    cnn.compile_model(learning_rate=0.0001)

    # Model summary
    print("\n" + "="*60)
    model.summary()
    print("="*60)

    # Train
    print("\n5. Training model...")
    print("Nhấn Ctrl+C để dừng training sớm (model tốt nhất sẽ được lưu)\n")

    history = cnn.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32,
        class_weights=class_weights
    )

    # Plot history
    print("\n6. Plotting training history...")
    cnn.plot_history()

    # Evaluate on test set
    print("\n7. Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    # Save final model
    model.save('models/final_model.h5')
    print("\n✓ Đã lưu model: models/final_model.h5")

    # Save training info
    training_info = {
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'num_classes': int(num_classes),
        'classes': le.classes_.tolist(),
        'input_shape': list(input_shape),
        'architecture': 'advanced' if choice == "2" else 'basic'
    }

    with open('models/training_info.json', 'w') as f:
        json.dump(training_info, f, indent=2)

    print("\n✅ HOÀN THÀNH BƯỚC 3!")
    print("Tiếp theo: Chạy 4_evaluate_model.py")


if __name__ == "__main__":
    main()
