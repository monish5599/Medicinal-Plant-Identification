
# 🌿 Medicinal Plant Identification Using Deep Learning

## Project Overview

An AI-powered image classification project exploring medicinal plant identification using deep learning, computer vision, and web development.

The project implements three selectable neural network architectures and integrates trained models into an interactive Flask web application.

## Deep Learning Architectures

- **Custom CNN:** Spatial feature extraction using convolutional, pooling and dense layers.
- **ResNet152V2:** Transfer learning using ImageNet pretrained weights and residual connections.
- **VGG16:** Transfer learning using pretrained convolutional layers for feature extraction.

## Key Features

- Interactive image upload interface
- Automated image preprocessing
- Deep learning-based image classification
- Prediction confidence scores
- Three selectable model architectures
- Independent model training and evaluation
- Flask-based web application

## Technology Stack

- Python
- TensorFlow and Keras
- CNN, ResNet152V2 and VGG16
- NumPy and Pillow
- Flask
- HTML, CSS and JavaScript
- Git and GitHub

## System Architecture

```mermaid
flowchart TD
    A[Upload Plant Image] --> B[Flask Backend]
    B --> C[Image Preprocessing]
    C --> D[Selected Model]
    D --> E[CNN]
    D --> F[ResNet152V2]
    D --> G[VGG16]
    E --> H[Classification]
    F --> H
    G --> H
    H --> I[Prediction and Confidence Score]
```

## Installation

```bash
git clone https://github.com/monish5599/Medicinal-Plant-Identification.git
cd Medicinal-Plant-Identification
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py --model cnn
```

Open http://127.0.0.1:5000 in your browser.

## Model Training

```bash
python train.py --model cnn --epochs 5
python train.py --model resnet --epochs 5
python train.py --model vgg --epochs 5
```

Training requires the corresponding training and testing datasets.

## Current Status

- Custom CNN model available.
- ResNet152V2 and VGG16 training implementations available.
- The current saved CNN checkpoint uses crop disease labels. A medicinal plant dataset and corresponding trained checkpoint are required for medicinal species identification.
- Comparative model evaluation is pending.

## Future Enhancements

- Medicinal plant dataset integration
- Comparative model performance analysis
- Grad-CAM explainability
- Improved user interface
- Cloud deployment
- Mobile application integration

## Developer

**Monish V**

B.E. Computer Science and Engineering (AI & ML)

Passionate about Artificial Intelligence, Machine Learning, Computer Vision and Python Development.

GitHub: https://github.com/monish5599
