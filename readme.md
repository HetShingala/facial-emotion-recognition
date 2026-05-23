# 🎭 Facial Emotion Recognition using Deep Learning

A real-time **Facial Emotion Recognition System** built using **TensorFlow, OpenCV, and CNN**.  
The model is trained on facial emotion datasets and can detect emotions live through a webcam.

---

# 📌 Features

- Real-time facial emotion detection
- CNN-based deep learning model
- Webcam integration using OpenCV
- Detects multiple emotions:
  - Angry
  - Disgust
  - Fear
  - Happy
  - Neutral
  - Sad
  - Surprise
- Trained using grayscale facial images
- Google Colab compatible training pipeline

---

# 🧠 Tech Stack

| Technology | Usage |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning |
| OpenCV | Face Detection & Webcam |
| NumPy | Array Processing |
| Matplotlib | Visualization |
| Google Colab | Model Training |

---

# 📂 Project Structure

```bash
Facial-Emotion-Recognition/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── screenshots/
│   ├── output1.png
│   ├── output2.png
│   └── architecture.png
│
├── emotion_model.h5
├── train_emotion_model.py
├── drlproject.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# ⚙️ System Architecture

```mermaid
flowchart TD

A[Dataset] --> B[Image Preprocessing]
B --> C[Grayscale Conversion]
C --> D[Resize 48x48]
D --> E[CNN Model Training]

E --> F[Trained Model emotion_model.h5]

F --> G[Webcam Input]
G --> H[Face Detection using OpenCV]
H --> I[Emotion Prediction]
I --> J[Display Emotion on Screen]
```

---

# 🧱 CNN Architecture

```mermaid
flowchart LR

A[Input Image 48x48x1]
--> B[Conv2D 32 Filters]
--> C[MaxPooling]
--> D[Conv2D 64 Filters]
--> E[MaxPooling]
--> F[Flatten]
--> G[Dense Layer 128]
--> H[Dropout]
--> I[Softmax Output Layer]
```

---

# 🚀 Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/Facial-Emotion-Recognition.git

cd Facial-Emotion-Recognition
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Training the Model

Run:

```bash
python train_emotion_model.py
```

After training, the model will be saved as:

```bash
emotion_model.h5
```

---

# 🎥 Real-Time Webcam Detection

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

# 📸 Screenshots

## 🔹 Real-Time Emotion Detection

Place your screenshots inside:

```bash
screenshots/
```

Then add them like this:

### Webcam Detection

![Detection](screenshots/output1.png)

---

### Multiple Face Detection

![Detection](screenshots/output2.png)

---

# 📊 Model Performance

| Metric | Value |
|---|---|
| Test Accuracy | 52.81% |
| Input Size | 48x48 |
| Epochs | 15 |
| Batch Size | 64 |

---

# 🔮 Future Improvements

- Improve accuracy using Transfer Learning
- Deploy as a Web Application
- Add Attention Mechanisms
- Mobile App Integration
- Real-time analytics dashboard

---

# 👨‍💻 Author

## Het Shingala

B.Tech ICT Engineering  
Deep Learning & AI Enthusiast

---

# ⭐ If you like this project

Give it a ⭐ on GitHub!