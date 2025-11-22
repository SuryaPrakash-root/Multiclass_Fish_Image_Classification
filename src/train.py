import os
# Fix for macOS mutex crash with TensorFlow
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from src.data_loader import get_data_generators
from src.models import create_custom_cnn, create_transfer_model
from src.utils import plot_history

def train(data_dir, model_name, epochs=20, batch_size=32, learning_rate=0.001):
    """
    Trains the specified model.
    """
    # Data Generators
    train_gen, val_gen = get_data_generators(data_dir, batch_size=batch_size)
    num_classes = train_gen.num_classes
    input_shape = train_gen.image_shape

    print(f"Found {num_classes} classes: {list(train_gen.class_indices.keys())}")

    # Model Creation
    if model_name.lower() == 'custom_cnn':
        model = create_custom_cnn(input_shape, num_classes)
    else:
        model = create_transfer_model(model_name, input_shape, num_classes, fine_tune=False)

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Callbacks
    os.makedirs('models', exist_ok=True)
    checkpoint_path = f"models/{model_name}_best.h5"
    callbacks = [
        ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]

    # Train
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )

    # Plot history
    plot_history(history, save_path=f"models/{model_name}_history.png")
    print(f"Training complete. Best model saved to {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fish Image Classification Model")
    parser.add_argument('--data_dir', type=str, default='data', help='Path to dataset')
    parser.add_argument('--model', type=str, default='custom_cnn', 
                        choices=['custom_cnn', 'vgg16', 'resnet50', 'mobilenet', 'inceptionv3', 'efficientnetb0'],
                        help='Model architecture to train')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    
    args = parser.parse_args()
    
    train(args.data_dir, args.model, args.epochs, args.batch_size)
