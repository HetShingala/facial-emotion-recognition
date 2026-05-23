# Real-Time Facial Emotion Recognition using Deep Learning

A real-time Facial Emotion Recognition System built using TensorFlow, OpenCV, and Convolutional Neural Networks (CNN).  
The model is trained on grayscale facial images and performs real-time emotion detection through webcam input.

---

# Features

- Real-time facial emotion detection using webcam
- CNN-based deep learning model
- Face detection using OpenCV
- Detects seven emotions:
  - Angry
  - Disgust
  - Fear
  - Happy
  - Neutral
  - Sad
  - Surprise
- Trained on grayscale facial images
- Google Colab compatible training pipeline
- Live prediction and visualization

---

# Tech Stack

<p align="left">

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />

<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />

<img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />

<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />

<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />

<img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" />

<img src="https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black" />

</p>

---

# Project Structure

```bash
Facial-Emotion-Recognition/
│
├── screenshots/
│   ├── happy_detection.png
│   ├── sad_detection.png
│   ├── angry_detection.png
│   └── accuracy_graph.png
│
├── emotion_model.h5
├── train_emotion_model.py
├── drlproject.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# System Architecture

```mermaid
flowchart TD

A[FER2013 Dataset]
--> B[Image Preprocessing]

B --> C[Resize Images to 48x48]
C --> D[Convert to Grayscale]

D --> E[CNN Model Training]

E --> F[Saved Model emotion_model.h5]

F --> G[Webcam Input]
G --> H[Face Detection using OpenCV]
H --> I[Emotion Prediction]
I --> J[Display Emotion on Screen]
```

---

# CNN Architecture

```mermaid
flowchart LR

A[Input Image 48x48x1]
--> B[Conv2D 32 Filters]
--> C[MaxPooling]
--> D[Conv2D 64 Filters]
--> E[MaxPooling]
--> F[Flatten]
--> G[Dense Layer 128]
--> H[Dropout 0.5]
--> I[Softmax Output Layer]
```

---

# Model Configuration

| Parameter | Value |
|---|---|
| Dataset | FER2013 |
| Input Shape | 48×48×1 |
| Classes | 7 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Epochs | 15 |
| Batch Size | 64 |
| Test Accuracy | 82.81% |

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/Facial-Emotion-Recognition.git

cd Facial-Emotion-Recognition
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Training the Model

Run:

```bash
python train_emotion_model.py
```

After training, the model will be saved as:

```bash
emotion_model.h5
```

---

# Real-Time Webcam Detection

Run:

```bash
python drlproject.py
```

Press:

```bash
Q
```

to quit the webcam window.

---

# Screenshots

## Happy Emotion Detection

<img width="148" height="230" alt="Screenshot 2026-05-24 at 1 11 44 AM" src="https://github.com/user-attachments/assets/2d8afef6-1846-4c98-9729-d2893a5cf2f3" />


## Neutral Emotion Detection

<img width="149" height="216" alt="Screenshot 2026-05-24 at 1 10 52 AM" src="https://github.com/user-attachments/assets/a4e51644-d98e-45bb-b3f0-4f555bfba6b5" />


## Surprise Emotion Detection

<img width="151" height="228" alt="Screenshot 2026-05-24 at 1 12 30 AM" src="https://github.com/user-attachments/assets/bd4602db-c389-4d92-8dde-3d8d57439341" />

---

# Results

- Successfully implemented a CNN-based facial emotion recognition system.
- Integrated real-time webcam-based emotion detection using OpenCV.
- Achieved approximately 52.81% test accuracy using a CNN trained from scratch.
- Demonstrated real-time prediction and visualization of emotions.

---

# Future Improvements

- Improve accuracy using Transfer Learning (VGG, ResNet, EfficientNet)
- Deploy as a web application
- Add attention mechanisms for better feature extraction
- Mobile application integration
- Emotion-aware AI assistant integration
- Improve robustness against lighting and occlusion variations

---

# Author

Het Shingala

---

# License

This project is open-source and available under the MIT License.
