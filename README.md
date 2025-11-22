# Multiclass Fish Image Classification

This project classifies fish images into multiple categories using Deep Learning. It involves training a custom CNN and leveraging Transfer Learning with pre-trained models (VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0). The final model is deployed using a Streamlit web application.

## Project Structure
```
.
├── app/
│   └── app.py              # Streamlit application
├── data/                   # Dataset directory (Place your 'Fish_Dataset' here)
├── models/                 # Saved models
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Data preprocessing and augmentation
│   ├── train.py            # Training logic
│   ├── evaluate.py         # Evaluation metrics
│   └── utils.py            # Helper functions
├── requirements.txt        # Dependencies
└── README.md               # Project documentation
```

## Setup

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Dataset:**
    - Place your fish image dataset in the `data/` directory.
    - The structure should be:
        ```
        data/
        ├── Class1/
        │   ├── img1.jpg
        │   └── ...
        ├── Class2/
        │   └── ...
        └── ...
        ```

## Usage

### Training
To train a model, use `src/train.py`. You can specify the model architecture, epochs, and batch size.

**Example: Train Custom CNN**
```bash
python3 src/train.py --model custom_cnn --epochs 20
```

**Example: Train VGG16 (Transfer Learning)**
```bash
python3 src/train.py --model vgg16 --epochs 10
```

**Available Models:**
- `custom_cnn`
- `vgg16`
- `resnet50`
- `mobilenet`
- `inceptionv3`
- `efficientnetb0`

### Evaluation
To evaluate a trained model:
```bash
python3 src/evaluate.py --model_path models/custom_cnn_best.h5
```

### Deployment
Run the Streamlit app:
```bash
streamlit run app/app.py
```
