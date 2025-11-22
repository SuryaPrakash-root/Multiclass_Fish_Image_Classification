import argparse
import numpy as np
import os
# Fix for macOS mutex crash with TensorFlow
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score
from src.data_loader import get_data_generators
from src.utils import plot_confusion_matrix, save_model_performance

def evaluate(data_dir, model_path, batch_size=32):
    """
    Evaluates the trained model.
    """
    # Load Data (Validation set as test set for now, or separate test set if available)
    # Note: In a real scenario, we should have a separate test set. 
    # Here we use the validation generator for demonstration of evaluation logic.
    _, val_gen = get_data_generators(data_dir, batch_size=batch_size, validation_split=0.2)
    
    # Load Model
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)
    
    # Predict
    print("Generating predictions...")
    val_gen.reset()
    y_pred_probs = model.predict(val_gen)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes
    class_labels = list(val_gen.class_indices.keys())
    
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=class_labels))
    
    # Save Metrics
    model_name = model_path.split('/')[-1].replace('.h5', '')
    save_model_performance(model_name, {'Accuracy': acc}, f"models/{model_name}_metrics.txt")
    
    # Plot Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, class_labels, save_path=f"models/{model_name}_cm.png")
    print(f"Evaluation complete. Results saved to models/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Fish Image Classification Model")
    parser.add_argument('--data_dir', type=str, default='data', help='Path to dataset')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model .h5 file')
    
    args = parser.parse_args()
    
    evaluate(args.data_dir, args.model_path)
