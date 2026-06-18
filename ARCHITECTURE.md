# Neuro-Age Analyzer System Architecture

This document outlines the software architecture and directory layout of the Neuro-Age Analyzer System.

---

## 🏛️ High-Level Architecture Overview

The system follows a classic **Client-Server Architecture** designed to run locally:

```mermaid
graph TD
    Client[Frontend: Single-Page HTML5/JS/CSS App] <-->|HTTP REST / Streams| Server[Backend: FastAPI / Uvicorn Server]
    Server <-->|File Reads/Writes| Disk[Local Storage: Data & Checkpoints]
    Server -->|Inference / Backprop| PyTorch[PyTorch 3D CNN Model]
    Server -->|Generate MRI| NumPy[NumPy Simulation Engine]
```

1. **Client (Frontend)**: A modern, single-page dashboard built with Vanilla HTML5, CSS3, and JavaScript. It communicates with the backend via JSON API calls and displays MRI slices via standard image streams.
2. **Server (Backend)**: Built with **FastAPI** and served using **Uvicorn**. It handles the CPU/GPU scheduling, dataset generation, training tasks in background threads, and 3D image slice rendering.
3. **Deep Learning Engine**: Built on **PyTorch**, loading 3D neural volumes to output predicted brain age and computing gradient-based saliency maps for Explainable AI (XAI).

---

## 📁 Directory Structure & "What Contains What"

Below is the directory map of the project, explaining the purpose of each file and folder:

```
new3/
│
├── requirements.txt         # List of Python dependencies (FastAPI, PyTorch, Nibabel, Matplotlib, etc.)
├── run.py                   # Main bootstrap script to verify data/models and start the server
│
├── backend/                 # Python FastAPI Backend Source Code
│   ├── __init__.py
│   ├── main.py              # REST API Router, static directories mounting, and thread locking
│   ├── model.py             # PyTorch 3D CNN model architecture definition
│   ├── predict.py           # MRI loading, PyTorch forward/backward pass, and 2D matplotlib rendering
│   ├── synthetic.py         # NumPy-based brain simulator creating artificial MRI scans
│   └── train.py             # PyTorch training loop, data loaders, validation splits, and log writer
│
├── frontend/                # Client-Side Frontend Files
│   ├── index.html           # Main dashboard UI structure
│   ├── css/
│   │   └── style.css        # Dashboard styling, layout grids, animations, and custom theme
│   └── js/
│       └── app.js           # AJAX API communication, client-side state, chart.js, and slice rendering
│
├── models/                  # Persisted Model Checkpoints & Training Logs
│   ├── brain_age_model.pth  # Serialized weights of the best performing 3D CNN model
│   └── training_status.json # JSON log of the last training run (train/val losses, MAE, state)
│
└── data/                    # Local Storage for MRI Scans & Cached Intermediates
    ├── synthetic/           # Generated NIfTI files (*.nii.gz) used for training/inference
    ├── uploads/             # Place for user-uploaded custom .nii/.nii.gz scans
    └── cache/               # Compressed NumPy (.npz) files containing predictions + saliency volumes
```

---

## ⚙️ Key Subsystems & Data Flow

### 1. Synthetic Brain Generation Pipeline
To run without requiring confidential real patient scans, the system includes a mathematical brain simulator in [synthetic.py](file:///Users/OMEN/Desktop/new3/backend/synthetic.py):
1. Creates a `64x64x64` coordinate grid.
2. Sets gray-matter, white-matter, CSF, and ventricle boundaries using geometric formula functions.
3. Incorporates **atrophy modeling** depending on input target `age`:
   - Ventricles are expanded symmetrically.
   - Cortical thickness is thinned.
   - Inner white matter is slightly retracted.
4. Applies a 3D box-blur filter to simulate MRI voxel scanner resolution and appends Gaussian noise.
5. Saves the final volume using **Nibabel** as a standard medical imaging NIfTI file (`.nii.gz`).

### 2. Prediction & Saliency Visualization Pipeline
When a user selects a file and clicks "Run Brain Age Prediction":

```mermaid
sequenceDiagram
    participant UI as Client (app.js)
    participant API as FastAPI (main.py)
    participant ML as Prediction Engine (predict.py)
    
    UI->>API: POST /api/predict (filename or file upload)
    API->>ML: predict_brain_age_with_saliency(file_path, model, device)
    activate ML
    Note over ML: Load NIfTI volume & normalize voxels to [0,1]
    Note over ML: Set input_tensor.requires_grad = True
    Note over ML: Forward pass -> predicted_age
    Note over ML: Backward pass w.r.t input volume
    Note over ML: Compute Saliency: abs(input_tensor.grad)
    ML-->>API: Return volume, predicted_age, saliency_map
    deactivate ML
    Note over API: Cache 3D arrays to data/cache/{session_id}.npz
    API-->>UI: Return session_id, predicted_age, BAG index, classification
    UI->>API: GET /api/slice/{session_id}/{axis}/{slice_idx}?overlay=true
    API->>UI: Dynamic PNG stream of slice overlaid with heatmap
```

### 3. Background Model Training
Training 3D CNNs is computationally intensive. To prevent HTTP timeout errors, training is executed in a background thread in [train.py](file:///Users/OMEN/Desktop/new3/backend/train.py):
- A `threading.Lock` restricts training to one concurrent run.
- It splits the `data/synthetic` files (80% train, 20% validation).
- Uses PyTorch's `DataLoader` to feed batches of size 4.
- During training, it saves updates after every epoch to [training_status.json](file:///Users/OMEN/Desktop/new3/models/training_status.json).
- The client-side UI polls `GET /api/train/status` every second to update the charts and progress bar without blocking.
- Saves the model checkpoints to `brain_age_model.pth` only when validation loss improves.

---

## 🧠 Deep Learning Model Architecture

The regression model [BrainAge3DCNN](file:///Users/OMEN/Desktop/new3/backend/model.py) is a 3D Convolutional Neural Network consisting of:

- **Input**: Shape `(B, 1, 64, 64, 64)` representing batch, channels, depth, height, and width.
- **Convolutions**: 4 consecutive blocks of `Conv3D` -> `BatchNorm3D` -> `ReLU` -> `MaxPool3D`.
  - Block 1: `1 -> 16` channels, pooling reduces dimensions to `32x32x32`.
  - Block 2: `16 -> 32` channels, pooling reduces dimensions to `16x16x16`.
  - Block 3: `32 -> 64` channels, pooling reduces dimensions to `8x8x8`.
  - Block 4: `64 -> 128` channels, pooling reduces dimensions to `4x4x4`.
- **Pooling**: `AdaptiveAvgPool3D((1, 1, 1))` reduces the spatial representation to a 1D vector of shape `(B, 128)`.
- **Regressor**: Two linear layers `Linear(128, 64)` -> `ReLU` -> `Dropout(0.2)` -> `Linear(64, 1)`.
- **Output**: Single scalar value `(B,)` mapping to estimated age.

---

## 🔬 Explainable AI (XAI) Implementation

To build clinical trust, the system implements **Vanilla Saliency Maps** in PyTorch:
1. When running inference, we track gradients on the input MRI tensor: `input_tensor.requires_grad = True`.
2. Following the forward pass, we execute `predicted_age_tensor.backward()`.
3. The gradients `input_tensor.grad` represent how much a minute change in a specific voxel's intensity would influence the model's final estimated age.
4. We extract the absolute gradient value and normalize it to `[0, 1]`.
5. The 2D slice renderer matches this with a `'jet'` colormap and overlays it on the grayscale anatomical slice where values exceed a noise threshold (0.12).
