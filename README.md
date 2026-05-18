# Pneumonia Detector
### *Deep Learning Chest X-Ray Classifier*

A clean, easy-to-use web application built with Streamlit and TensorFlow to help detect pneumonia from chest X-ray images in real-time. I learned how to make this through the Inspirit AI program. 

---

## What It Does
This web app provides a simple interface where anyone can upload a digital chest X-ray image (in PNG, JPG, or JPEG format). Under the hood, a pre-trained Convolutional Neural Network (CNN) analyzes the image and instantly classifies it as either Normal or showing signs of Pneumonia, complete with a prediction confidence percentage.

## How It Works
The classification pipeline executes the following technical steps in real-time:
* **Image Upload:** The user uploads a chest X-ray using the app's drag-and-drop widget.
* **RGB Conversion:** The PIL image is converted to the RGB color space to ensure 3 color channels.
* **Resizing:** The image is resized to exactly `64x64` pixels, matching the dimensions the model was trained on.
* **Normalization:** Pixel values are converted to `float32` and divided by `255.0` to rescale them into a `[0.0, 1.0]` range.
* **Batch Expansion:** A batch dimension is added, shaping the array to `(1, 64, 64, 3)` for TensorFlow compatibility.
* **CNN Inference:** The pre-trained model runs a forward pass using a sigmoid activation function.
* **Classification Output:** Using a classification threshold of `0.5`, the app outputs the final diagnosis and confidence score.

## How to get it running

Get the app running locally on your machine in seconds:

1. **Activate your virtual environment:**
   ```bash
   source venv/bin/activate
   ```
2. **Install the dependencies:**
   ```bash
   python3 -m pip install -r requirements.txt
   ```
3. **Launch the application:**
   ```bash
   python3 -m streamlit run app.py
   ```
