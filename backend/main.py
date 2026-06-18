import os
import uuid
import glob
import threadpoolctl
import threading
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import torch

from backend.synthetic import generate_synthetic_brain, save_brain_nifti, generate_dataset
from backend.model import BrainAge3DCNN
from backend.train import train_model, TRAINING_STATUS, update_status_file, STATUS_FILE
from backend.predict import (
    load_trained_model,
    predict_brain_age_with_saliency,
    render_slice_to_png,
    cache_prediction_result,
    load_cached_prediction
)

# Initialize FastAPI
app = FastAPI(title="Brain Age Prediction API")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "synthetic")
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "brain_age_model.pth")

# Create folders
for d in [DATA_DIR, CACHE_DIR, UPLOAD_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# Device Configuration
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Load PyTorch Model (if trained)
model = load_trained_model(MODEL_PATH, device)

# Load training status from file on startup if available
if os.path.exists(STATUS_FILE):
    try:
        with open(STATUS_FILE, "r") as f:
            import json
            saved_status = json.load(f)
            TRAINING_STATUS.update(saved_status)
    except Exception as e:
        print("Could not load previous training status:", e)

@app.get("/api/status")
def get_status():
    """Returns general application status (model trained, dataset size)."""
    model_exists = os.path.exists(MODEL_PATH)
    file_pattern = os.path.join(DATA_DIR, "brain_age_*.nii.gz")
    synthetic_count = len(glob.glob(file_pattern))
    
    # Check device capability
    device_name = "CPU"
    if device.type == "mps":
        device_name = "Apple Silicon GPU (MPS)"
    elif device.type == "cuda":
        device_name = f"NVIDIA GPU (CUDA - {torch.cuda.get_device_name(0)})"
        
    return {
        "model_trained": model_exists,
        "synthetic_brains_count": synthetic_count,
        "device_running": device_name,
        "training_active": TRAINING_STATUS["status"] == "running"
    }

@app.get("/api/synthetic/list")
def list_synthetic_brains():
    """Lists all generated synthetic brains with their metadata."""
    file_pattern = os.path.join(DATA_DIR, "brain_age_*.nii.gz")
    files = glob.glob(file_pattern)
    brains = []
    
    for f in files:
        basename = os.path.basename(f)
        # Parse age and UUID
        import re
        match = re.search(r"brain_age_(\d+)_([a-f0-9]+)", basename)
        if match:
            age = int(match.group(1))
            uid = match.group(2)
            brains.append({
                "filename": basename,
                "age": age,
                "uid": uid
            })
            
    # Sort brains by age
    brains.sort(key=lambda x: x["age"])
    return brains

@app.post("/api/synthetic/generate")
def generate_single_synthetic(age: float = Query(..., ge=20, le=80)):
    """Generates a single synthetic brain file on request."""
    brain_id = str(uuid.uuid4())[:8]
    filename = f"brain_age_{int(age)}_{brain_id}.nii.gz"
    file_path = os.path.join(DATA_DIR, filename)
    
    try:
        volume = generate_synthetic_brain(age)
        save_brain_nifti(volume, file_path)
        return {
            "success": True,
            "filename": filename,
            "age": int(age),
            "uid": brain_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/predict")
def run_prediction(
    file: UploadFile = File(None),
    filename: str = Form(None),
    chronological_age: int = Form(45)
):
    """
    Runs brain age prediction.
    Accepts either an uploaded file, or the name of a pre-generated synthetic file.
    """
    global model
    # Reload model weights in case training completed recently
    model = load_trained_model(MODEL_PATH, device)
    
    # 1. Determine which file to process
    if file:
        # Save uploaded file
        file_id = str(uuid.uuid4())[:8]
        dest_filename = f"uploaded_{file_id}_{file.filename}"
        file_path = os.path.join(UPLOAD_DIR, dest_filename)
        with open(file_path, "wb") as f:
            f.write(file.file.read())
    elif filename:
        # Use synthetic file
        file_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Selected synthetic file not found.")
    else:
        raise HTTPException(status_code=400, detail="Must provide either an uploaded file or a synthetic filename.")
        
    # 2. Run prediction and generate saliency map
    try:
        volume, pred_age, saliency = predict_brain_age_with_saliency(file_path, model, device)
        
        # 3. Create session and cache 3D volumes
        session_id = str(uuid.uuid4())
        cache_prediction_result(CACHE_DIR, session_id, volume, saliency)
        
        # Calculate brain age gap (BAG)
        gap = pred_age - chronological_age
        
        # Classify the aging speed
        if gap < -3:
            classification = "young"
            desc = "Delayed Aging (Neuroprotective state)"
        elif gap > 3:
            classification = "accelerated"
            desc = "Accelerated Aging (Higher risk of cognitive decline)"
        else:
            classification = "normal"
            desc = "Normal Aging Process"
            
        return {
            "session_id": session_id,
            "predicted_age": round(pred_age, 2),
            "chronological_age": chronological_age,
            "brain_age_gap": round(gap, 2),
            "classification": classification,
            "description": desc,
            "dimensions": {
                "sagittal": volume.shape[0],
                "coronal": volume.shape[1],
                "axial": volume.shape[2]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/api/slice/{session_id}/{axis}/{slice_idx}")
def get_slice(
    session_id: str,
    axis: str,
    slice_idx: int,
    overlay: bool = Query(False),
    alpha: float = Query(0.45)
):
    """
    Renders and returns a 2D PNG slice from the cached prediction session.
    """
    if axis not in ['sagittal', 'coronal', 'axial']:
        raise HTTPException(status_code=400, detail="Invalid axis. Choose: sagittal, coronal, axial")
        
    volume, saliency = load_cached_prediction(CACHE_DIR, session_id)
    if volume is None or saliency is None:
        raise HTTPException(status_code=404, detail="Prediction session not found or expired.")
        
    try:
        img_bytes = render_slice_to_png(volume, saliency, axis, slice_idx, overlay=overlay, alpha=alpha)
        import io
        return StreamingResponse(io.BytesIO(img_bytes), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rendering error: {str(e)}")

# Lock to ensure only one training process runs
training_lock = threading.Lock()

def bg_train(data_dir: str, model_save_path: str, epochs: int, batch_size: int):
    with training_lock:
        try:
            train_model(data_dir, model_save_path, epochs, batch_size)
        except Exception as e:
            global TRAINING_STATUS
            TRAINING_STATUS["status"] = "failed"
            TRAINING_STATUS["message"] = f"Training failed with error: {str(e)}"
            update_status_file()
            print(TRAINING_STATUS["message"])

@app.post("/api/train/start")
def start_training(epochs: int = Query(15, ge=1, le=50), batch_size: int = Query(4, ge=1, le=16)):
    """Triggers the model training loop in a background thread."""
    if TRAINING_STATUS["status"] == "running":
        return {"success": False, "message": "Training is already in progress."}
        
    # Check if we have at least 5 synthetic brains for training
    file_pattern = os.path.join(DATA_DIR, "brain_age_*.nii.gz")
    brains = glob.glob(file_pattern)
    if len(brains) < 5:
        # Pre-generate 10 synthetic brains so training can work immediately if empty
        print("Generating starting dataset for training...")
        generate_dataset(DATA_DIR, num_samples=10)
        
    t = threading.Thread(
        target=bg_train,
        args=(DATA_DIR, MODEL_PATH, epochs, batch_size),
        daemon=True
    )
    t.start()
    return {"success": True, "message": f"Training started in the background for {epochs} epochs."}

@app.get("/api/train/status")
def get_training_status():
    """Returns the current training logs and status."""
    return TRAINING_STATUS

# Serve Frontend
@app.get("/")
def serve_index():
    """Serves the main single-page application dashboard."""
    index_path = os.path.join(BASE_DIR, "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Welcome to the Brain Age Prediction API. Frontend files are missing."}

# Mount css and js directories
app.mount("/css", StaticFiles(directory=os.path.join(BASE_DIR, "frontend", "css")), name="css")
app.mount("/js", StaticFiles(directory=os.path.join(BASE_DIR, "frontend", "js")), name="js")
# Also mount uploaded/cached data for direct file visual checks if needed
app.mount("/cache", StaticFiles(directory=CACHE_DIR), name="cache")
