# 🔍 FakeXpose — Multimodal Deepfake Detection System

## 📌 Overview

**FakeXpose** is an end-to-end deepfake detection system that analyzes both video and audio for AI-generated manipulation. It exposes a **FastAPI REST backend** with a web frontend, supporting:

- 📹 **Video upload detection** — frame-level face analysis with weighted aggregation
- 🎙️ **Audio deepfake detection** — 170-dimensional acoustic feature vector with ensemble ML classifiers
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
Input Audio (.wav)
    │
    ▼
Feature Extraction (170-dimensional vector via librosa)
    ├── MFCCs — mean + std          (80 values, n_mfcc=40)
    ├── Delta MFCCs — mean          (40 values)
    ├── Chroma — mean + std         (24 values)
    ├── Spectral Centroid/BW/Rolloff (6 values)
    ├── Zero-Crossing Rate           (2 values)
    ├── RMS Energy                   (2 values)
    ├── Mel Spectrogram stats        (4 values)
    └── Tonnetz — mean + std        (12 values)
    │
    ▼
StandardScaler Normalization
    │
    ▼
Ensemble Classifier (best of: Random Forest · XGBoost · Gradient Boosting · SVM-RBF)
    │
    ▼
Final Verdict: REAL / FAKE + Confidence Score
```

**Best Model:** Random Forest / XGBoost (selected by AUC on held-out test set)  
**Feature Dimensionality:** 170  
**Sample Rate:** 16 kHz · 4-second clips  
**Accuracy: 97.5%** · **AUC: 0.997** on test set (400 samples)  
**Training set:** 2,000 balanced samples (1,000 real · 1,000 fake)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Video Upload | Analyze `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` (up to 200MB) |
| 🎙️ Audio Detection | Ensemble ML on 170-dim acoustic features (MFCC, Chroma, Mel, Tonnetz, etc.) |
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
│   ├── best_deepfake_model.h5              # Trained EfficientNetB0 video model
│   ├── deepfake_detector_model.pkl         # Trained audio ensemble model
│   ├── deepfake_detector_scaler.pkl        # StandardScaler for audio features
│   └── blaze_face_short_range.tflite       # MediaPipe face detector (auto-downloaded)
├── DeepRealVd.ipynb          # Video model training notebook (Google Colab)
├── DeepVoice.ipynb           # Audio model training notebook (Google Colab)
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
xgboost
librosa
joblib
qrcode
```

### 3. Add the models

Place your trained models at:
- `model/best_deepfake_model.h5` — video model
- `model/deepfake_detector_model.pkl` — audio ensemble model
- `model/deepfake_detector_scaler.pkl` — audio feature scaler

To train from scratch, open the respective notebooks in Google Colab (see [Training](#-training)).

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

### `POST /detect-audio`
Upload a `.wav` audio file for deepfake analysis.

**Request:** `multipart/form-data` — `file` (audio, `.wav`)  
**Response:**
```json
{
  "verdict": "FAKE",
  "confidence": 96.3,
  "real_probability": 0.037,
  "fake_probability": 0.963
}
```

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

### 🎬 Video Model (`DeepRealVd.ipynb`)

#### Dataset
- **DeepFakeDetection (DFD)** by Google/FaceForensics++
- Original sequences + manipulated sequences
- Frames extracted at 1 per 10 frames, up to 30 frames/video
- Face crops with 20px padding via MediaPipe

#### Training Details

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

#### Key Engineering Notes

> **Preprocessing mismatch fix:** EfficientNetB0's `preprocess_input` is an *internal layer* — the model expects raw `[0, 255]` float32 pixels. Applying normalization before feeding the model causes double-normalization and ~50% output garbage.

> **Label inversion fix:** `image_dataset_from_directory` assigns labels alphabetically: `fake/ → 0`, `real/ → 1`. The sigmoid output is therefore `P(real)`, so `fake_probability = 1.0 − sigmoid_output`.

---

### 🎙️ Audio Model (`DeepVoice.ipynb`)

#### Dataset
- Custom dataset: 6,298 real · 3,696 fake `.wav` files
- 1,000 samples per class used for training (balanced)
- 80/20 train/test split, stratified

#### Feature Extraction

Each audio clip is loaded at 16 kHz for 4 seconds and converted to a **170-dimensional** feature vector:

| Feature Group | Dimensions | Description |
|---|---|---|
| MFCCs (mean + std) | 80 | 40 coefficients × 2 stats |
| Delta MFCCs (mean) | 40 | First-order MFCC derivatives |
| Chroma (mean + std) | 24 | 12 pitch classes × 2 stats |
| Spectral features | 6 | Centroid, bandwidth, rolloff (mean + std each) |
| Zero-crossing rate | 2 | Mean + std |
| RMS energy | 2 | Mean + std |
| Mel spectrogram | 4 | Mean, std, max, min (dB scale) |
| Tonnetz | 12 | 6 tonal dimensions × 2 stats |

#### Classifiers Trained & Compared

| Model | Accuracy | AUC |
|---|---|---|
| Random Forest (200 trees) | **97.50%** | **0.9968** |
| XGBoost (200 estimators) | 97.50% | 0.9967 |
| Gradient Boosting (150 est.) | — | — |
| SVM (RBF kernel) | — | — |

The best-performing model (selected by AUC) is saved as `deepfake_detector_model.pkl` alongside its `StandardScaler`.

---

## 📊 Results

### Video Detection (EfficientNetB0)

| Metric | Value |
|---|---|
| Accuracy | **95%** |
| Dataset | DeepFakeDetection (DFD) |
| Frames per video | 40 (sampled) |
| Face detection | MediaPipe BlazeFace |

### Audio Detection (Ensemble ML)

| Metric | Value |
|---|---|
| Accuracy | **97.5%** |
| AUC | **0.997** |
| Features | 170-dim (MFCC, Delta, Chroma, Mel, Tonnetz, Spectral, ZCR, RMS) |
| Best Classifier | Random Forest / XGBoost |

---

## 🔥 Grad-CAM Explainability

FakeXpose uses **input-gradient saliency** (a Grad-CAM variant) to highlight which facial regions drove the real/fake decision:

- **Red/Yellow** — high attention regions (eyes, mouth, nose bridge — where deepfake artifacts concentrate)
- **Blue** — low attention regions
- Implemented via `tf.GradientTape` on the input tensor — avoids graph-splitting issues with EfficientNet loaded from `.h5`

![GradCAM](/Grad.jpeg)
---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| ML Framework | TensorFlow / Keras · scikit-learn · XGBoost |
| Video Model | EfficientNetB0 |
| Audio Model | Random Forest / XGBoost (ensemble, best by AUC) |
| Audio Features | librosa (MFCC, Chroma, Mel, Tonnetz, Spectral) |
| Face Detection | MediaPipe Tasks API (BlazeFace) |
| Video Processing | OpenCV |
| Frontend | HTML / CSS / JavaScript |
| Deployment | ngrok (tunnel) |
| Training | Google Colab |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.
