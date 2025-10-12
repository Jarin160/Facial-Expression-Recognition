# Facial Emotion Recognition Project

This project implements a **Facial Emotion Recognition (FER)** system using a **Convolutional Neural Network (CNN)** built with **TensorFlow and Keras**.  

---

## 🎯 Objectives

The main objectives of this project are:

- To build a **CNN model** capable of classifying facial emotions from images.
- To visualize the results by displaying sample images with their **actual and predicted emotions**.

---

## Dataset overview
The model is trained on the **FER2013 dataset** - (https://www.kaggle.com/datasets/msambare/fer2013)
It contains grayscale images of faces categorized into seven emotion classes:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

---

## 🏗️ Model Architecture

The model is a **custom-built Convolutional Neural Network (CNN)**.

### **Data Preprocessing**
Data is preprocessed and augmented using **ImageDataGenerator** to improve generalization:
- Image Size - (48 x 48 x 1)
- Rescaling pixel values (0–1)
- Rotation
- Shear
- Zoom
- Width & height shift
- Horizontal flip
  
---

### **Architecture Summary**
- **Convolutional Modules (x3)**  
  Each module contains:
  - Two `Conv2D` layers  
  - `BatchNormalization`  
  - `ReLU` activation  
  - `MaxPooling2D`  
  These layers help the model learn hierarchical features from facial images.

- **Flatten Layer** 

- **Fully Connected Layers (x3)**  
  Dense layers with `BatchNormalization` and `ReLU` activation for deeper representation learning.

- **Output Layer**  
  - Dense layer with **softmax activation**
  - Outputs probabilities for the **7 emotion classes**

---

## ⚙️ Model Compilation & Training

- **Optimizer:** `Adam`  
- **Loss Function:** `categorical_crossentropy`  
- **Metrics:** `accuracy`  
- **Epochs:** `50`  
- **Callback:** `ModelCheckpoint`

---

## Dependencies
- numpy
- matplotlib
- opendatabase
- tensorflow
