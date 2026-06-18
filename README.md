# Neuro-Age Analyzer System

The **Neuro-Age Analyzer System** is an interactive, deep learning-powered medical imaging application designed to estimate brain age from 3D MRI scans (in NIfTI format: `.nii` or `.nii.gz`) and visualize the results. The system uses a 3D Convolutional Neural Network (3D CNN) built on PyTorch and generates explainable AI (XAI) saliency maps that highlight specific brain regions contributing to estimated aging.

This project comes equipped with a mock **Synthetic Brain Generator** (simulating ventricle expansion, cortical thinning, and white matter reduction corresponding to age) allowing for testing, visualization, and model training without requiring real patient data.

---

## 🚀 Quick Start & Run Commands

Follow these steps to run the application locally on your machine.

### 1. Prerequisites
- **Python**: Version `3.8` to `3.11` is recommended.
- **Operating System**: macOS (Intel or Apple Silicon), Windows, or Linux.

### 2. Set Up the Virtual Environment
An existing virtual environment (`venv`) is present in this workspace with all dependencies installed. To activate it and run:

**On macOS / Linux:**
```bash
# 1. Activate the virtual environment
source venv/bin/activate

# 2. Run the application bootstrap script
python run.py
```

**On Windows (Command Prompt):**
```cmd
# 1. Activate the virtual environment
venv\Scripts\activate.bat

# 2. Run the application bootstrap script
python run.py
```

**On Windows (PowerShell):**
```powershell
# 1. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# 2. Run the application bootstrap script
python run.py
```

Alternatively, you can run the bootstrap script directly without activating the shell:
```bash
./venv/bin/python run.py
```

---

## 🛠️ What the Bootstrap Script (`run.py`) Does
When you run `python run.py`, the bootstrap script automates the initialization sequence:
1. **Creates Necessary Folders**: Checks and creates `/data/synthetic`, `/data/uploads`, `/data/cache`, and `/models`.
2. **Generates Synthetic Dataset**: If less than 10 synthetic brains exist in `data/synthetic`, it generates 15 sample brains with simulated ages ranging from 20 to 80.
3. **Trains a Quick Baseline Model**: If `models/brain_age_model.pth` does not exist, it automatically trains a 3-epoch baseline model so the prediction functionality works immediately.
4. **Starts the FastAPI Web Server**: Launches the Uvicorn server at [http://127.0.0.1:8000](http://127.0.0.1:8000) with auto-reload enabled.

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser to access the dashboard.

---

## 🌟 Core Features

1. **Interactive 3D Slice Viewer**:
   - Inspect anatomical brain slices across three planes: **Axial**, **Coronal**, and **Sagittal**.
   - Move through 64 slices using a slider.
2. **Explainable AI (Saliency Maps)**:
   - Toggle **Saliency Map Overlay** to visualize the gradients of the model prediction backpropagated to the input MRI volume.
   - Adjust transparency/opacity of the overlay. Highly active areas indicate regions the model focused on (e.g. ventricles or cortex) to estimate the age.
3. **Model Training Studio**:
   - Train the 3D CNN directly from the UI. Select the number of epochs and batch size.
   - Monitor real-time training progress, training vs. validation loss curves, and Mean Absolute Error (MAE) via an embedded line chart.
4. **Cohort Comparison & Diagnostics**:
   - Compare the subject's **Brain Age Gap (BAG)** (Estimated Brain Age minus Chronological Age) against healthy reference curves.
   - Categorizes aging as *Delayed (neuroprotective)*, *Normal*, or *Accelerated*.
   - Receives personalized clinical advice based on the gap.

---

## 📡 Backend API Endpoints

The backend exposes a FastAPI REST API:

- `GET /api/status`: Returns application state, model training status, dataset count, and active hardware device (e.g. CPU or Apple Silicon GPU).
- `GET /api/synthetic/list`: Lists all generated synthetic brains metadata (age, UUID, file name).
- `POST /api/synthetic/generate`: Generates a single synthetic brain MRI `.nii.gz` file for a specified age (20 to 80).
- `POST /api/predict`: Runs inference on an uploaded NIfTI scan or pre-generated synthetic brain. Returns predicted age, brain age gap (BAG), clinical classification, and a unique `session_id`.
- `GET /api/slice/{session_id}/{axis}/{slice_idx}`: Dynamically renders a 2D PNG slice from the cached 3D prediction volume, with optional saliency overlay.
- `POST /api/train/start`: Triggers a background model training thread.
- `GET /api/train/status`: Returns current training status (active, epoch loss logs, and MAE tracking).
