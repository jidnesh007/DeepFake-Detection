# 🔍 FakeXpose — Multimodal Deepfake Detection System

## 📌 Overview

**FakeXpose** is an end-to-end deepfake detection system that analyzes both video and audio for AI-generated manipulation. It exposes a **FastAPI REST backend** with a web frontend, supporting:

- 📹 **Video upload detection** — frame-level face analysis with weighted aggregation
- 🎙️ **Audio deepfake detection** — MFCC + Mel-spectrogram features with CNN-LSTM
- 🖥️ **Live webcam analysis** — real-time per-frame inference
- 🔥 **Grad-CAM explainability** — saliency heatmaps showing which facial regions drove the decision
- 📡 **QR-code shareable** — expose your local server via ngrok

---

## 🏗️ Architecture

### 🎬 Video Detection Pipeline

```
Input Video
    │
    ▼
Frame Sampling (40 evenly-spaced frames)
    │
    ▼
Face Detection (MediaPipe BlazeFace — Tasks API)
    │
    ▼
Face Crop + Preprocessing (raw [0,255] float32 → EfficientNetB0 internal scaling)
    │
    ▼
EfficientNetB0 Backbone (pretrained ImageNet, fine-tuned)
    │
    ▼
Binary Classification Head (sigmoid → P(real))
    │
    ▼
Weighted Frame Aggregation (face-confidence weighted)
    │
    ▼
Final Verdict: REAL / FAKE + Confidence Score
```

**Model:** EfficientNetB0 fine-tuned on the [DeepFakeDetection (DFD)](https://ai.googleblog.com/2019/09/contributing-data-to-deepfake-detection.html) dataset  
**Training Loss:** Focal Loss (γ=2.0, α=0.25) to handle class imbalance  
**Augmentation:** Random flips, rotations, brightness/contrast adjustments  
**Accuracy: 95%** on held-out validation set

### 🎙️ Audio Detection Pipeline

```
Input Audio
    │
    ├──▶ MFCC Features (Mel-Frequency Cepstral Coefficients)
    │
    └──▶ Mel-Spectrogram Features
             │
             ▼
        CNN Feature Extractor
             │
             ▼
        LSTM Temporal Modelling
             │
             ▼
        Dense Classification Head
             │
             ▼
    Final Verdict: REAL / FAKE + Confidence Score
```

**Accuracy: 97%** on test set

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Video Upload | Analyze `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` (up to 200MB) |
| 🎙️ Audio Detection | CNN-LSTM on MFCC + Mel-spectrogram features |
| 📷 Live Webcam | Real-time per-frame deepfake scoring via `/detect-frame` |
| 🔥 Grad-CAM | Saliency heatmaps on face crops via input-gradient method |
| 📊 Frame Stats | Per-frame fake probability, face detection confidence, weighted verdict |
| 🩺 Health & Diagnostics | `/health`, `/diagnose`, `/diagnose-video` debug endpoints |
| 🌐 Web UI | Fully-featured frontend served from `static/index.html` |
| 📱 QR Code | Share your local ngrok URL instantly via `qr.py` |

---

## 📁 Project Structure

```
DeepReal/
├── main.py                  # FastAPI backend — video detection API (v3.2)
├── static/
│   └── index.html           # Web frontend
├── model/
│   ├── best_deepfake_model.h5          # Trained EfficientNetB0 video model
│   └── blaze_face_short_range.tflite   # MediaPipe face detector (auto-downloaded)
├── DeepRealVd.ipynb          # Training notebook (Google Colab)
├── qr.py                    # Generate QR code for ngrok URL
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended)
- [ngrok](https://ngrok.com/) (optional, for remote access)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/DeepReal.git
cd DeepReal
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Key dependencies:**
```
tensorflow>=2.12
fastapi
uvicorn
opencv-python-headless
mediapipe>=0.10
numpy
scikit-learn
qrcode
```

### 3. Add the model

Place your trained model at `model/best_deepfake_model.h5`.  
To train from scratch, open `DeepRealVd.ipynb` in Google Colab (see [Training](#-training)).

### 4. Run the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.

### 5. (Optional) Share via ngrok

```bash
ngrok http 8000
```

Then update the URL in `qr.py` and run:

```bash
python qr.py
```

---

## 🔌 API Reference

### `POST /detect`
Upload a video file for deepfake analysis.

**Request:** `multipart/form-data` — `file` (video)  
**Response:**
```json
{
  "verdict": "FAKE",
  "confidence": 0.87,
  "fake_probability": 0.94,
  "real_probability": 0.06,
  "frames_analyzed": 40,
  "faces_detected": 38,
  "frame_stats": [ ... ]
}
```

---

### `POST /detect-gradcam`
Like `/detect` but also returns Grad-CAM heatmap images for up to 6 frames.

---

### `POST /detect-frame`
Send a single base64-encoded webcam frame for real-time inference.

**Request body:**
```json
{ "image": "data:image/jpeg;base64,..." }
```

---

### `POST /detect-frame-gradcam`
Like `/detect-frame` but returns a saliency heatmap overlay alongside the verdict.

---

### `GET /health`
Returns model load status and preprocessing strategy.

---

### `GET /diagnose`
Returns raw sigmoid output on a synthetic test image — useful for verifying the model is working correctly.

---

### `POST /diagnose-video`
Upload a video and get raw per-face sigmoid outputs — use to confirm preprocessing is not double-applied.

---

## 🧪 Training

The full training pipeline is in `DeepRealVd.ipynb` (Google Colab).

### Dataset
- **DeepFakeDetection (DFD)** by Google/FaceForensics++
- Original sequences + manipulated sequences
- Frames extracted at 1 per 10 frames, up to 30 frames/video
- Face crops with 20px padding via MediaPipe

### Training Details

| Parameter | Value |
|---|---|
| Base Model | EfficientNetB0 (ImageNet weights) |
| Input Size | 224 × 224 |
| Batch Size | 32 |
| Loss | Focal Loss (γ=2.0, α=0.25) |
| Optimizer | Adam with ReduceLROnPlateau |
| Callbacks | EarlyStopping, ModelCheckpoint |
| Precision | Mixed Float16 |
| Class Balancing | `compute_class_weight('balanced')` |

### Key Engineering Notes

> **Preprocessing mismatch fix:** EfficientNetB0's `preprocess_input` is an *internal layer* — the model expects raw `[0, 255]` float32 pixels. Applying normalization before feeding the model causes double-normalization and ~50% output garbage.

> **Label inversion fix:** `image_dataset_from_directory` assigns labels alphabetically: `fake/ → 0`, `real/ → 1`. The sigmoid output is therefore `P(real)`, so `fake_probability = 1.0 − sigmoid_output`.

---

## 📊 Results

### Video Detection (EfficientNetB0)

| Metric | Value |
|---|---|
| Accuracy | **95%** |
| Dataset | DeepFakeDetection (DFD) |
| Frames per video | 40 (sampled) |
| Face detection | MediaPipe BlazeFace |

### Audio Detection (CNN-LSTM)

| Metric | Value |
|---|---|
| Accuracy | **97%** |
| Features | MFCC + Mel-Spectrogram |
| Architecture | CNN → LSTM → Dense |

---

## 🔥 Grad-CAM Explainability

DeepReal uses **input-gradient saliency** (a Grad-CAM variant) to highlight which facial regions drove the real/fake decision:

- **Red/Yellow** — high attention regions (eyes, mouth, nose bridge — where deepfake artifacts concentrate)
- **Blue** — low attention regions
- Implemented via `tf.GradientTape` on the input tensor — avoids graph-splitting issues with EfficientNet loaded from `.h5`

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| ML Framework | TensorFlow / Keras |
| Video Model | EfficientNetB0 |
| Audio Model | CNN-LSTM |
| Face Detection | MediaPipe Tasks API (BlazeFace) |
| Video Processing | OpenCV |
| Frontend | HTML / CSS / JavaScript |
| Deployment | ngrok (tunnel) |
| Training | Google Colab |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

