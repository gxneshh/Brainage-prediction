import os
import re
import json
import glob
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from backend.model import BrainAge3DCNN

# Global dictionary to store real-time training status for FastAPI
TRAINING_STATUS = {
    "status": "idle",       # "idle", "running", "completed", "failed"
    "current_epoch": 0,
    "total_epochs": 0,
    "train_losses": [],
    "val_losses": [],
    "mae_losses": [],      # Mean Absolute Error in years
    "message": ""
}

STATUS_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/training_status.json"))

def update_status_file():
    """Saves the training status to a JSON file so the API can read it."""
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    with open(STATUS_FILE, "w") as f:
        json.dump(TRAINING_STATUS, f, indent=2)

class MRIDataset(Dataset):
    """
    Dataset to load 3D brain NIfTI scans and extract ages from filenames.
    Expects filenames like: brain_age_45_abc123.nii.gz
    """
    def __init__(self, file_paths):
        self.file_paths = file_paths
        self.labels = []
        
        for path in file_paths:
            basename = os.path.basename(path)
            # Find the number following 'brain_age_'
            match = re.search(r"brain_age_(\d+)", basename)
            if match:
                age = float(match.group(1))
            else:
                # Fallback if filename is custom
                age = 45.0
            self.labels.append(age)
            
    def __len__(self):
        return len(self.file_paths)
        
    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        
        # Load NIfTI file
        img = nib.load(file_path)
        data = img.get_fdata().astype(np.float32)
        
        # Normalize voxel intensities to [0, 1] if not already
        if data.max() > 0:
            data = data / data.max()
            
        # Add channel dimension: (1, D, H, W)
        data = np.expand_dims(data, axis=0)
        
        return torch.tensor(data), torch.tensor(label, dtype=torch.float32)

def train_model(data_dir: str, model_save_path: str, epochs: int = 15, batch_size: int = 4):
    """
    Trains the 3D CNN model on synthetic data.
    """
    global TRAINING_STATUS
    
    TRAINING_STATUS.update({
        "status": "running",
        "current_epoch": 0,
        "total_epochs": epochs,
        "train_losses": [],
        "val_losses": [],
        "mae_losses": [],
        "message": "Initializing training..."
    })
    update_status_file()
    
    # 1. Gather all synthetic NIfTI files
    file_pattern = os.path.join(data_dir, "brain_age_*.nii.gz")
    file_paths = glob.glob(file_pattern)
    
    if len(file_paths) < 5:
        TRAINING_STATUS["status"] = "failed"
        TRAINING_STATUS["message"] = f"Insufficient training data. Found only {len(file_paths)} files. Please generate at least 5 brains first."
        update_status_file()
        print(TRAINING_STATUS["message"])
        return
        
    # 2. Split into train and validation sets
    train_files, val_files = train_test_split(file_paths, test_size=0.2, random_state=42)
    
    train_dataset = MRIDataset(train_files)
    val_dataset = MRIDataset(val_files)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. Setup device, model, loss, optimizer
    # Use MPS (Apple Silicon GPU) if available, otherwise CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    model = BrainAge3DCNN().to(device)
    
    # Check if a model checkpoint already exists to resume from
    if os.path.exists(model_save_path):
        try:
            model.load_state_dict(torch.load(model_save_path, map_location=device))
            print("Loaded existing model weights to resume training.")
        except Exception as e:
            print(f"Could not load existing model weights ({e}), starting from scratch.")
            
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    print(f"Training on device: {device}")
    print(f"Train samples: {len(train_files)}, Val samples: {len(val_files)}")
    
    best_val_loss = float('inf')
    
    for epoch in range(1, epochs + 1):
        # Training loop
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(x_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x_batch.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation loop
        model.eval()
        val_loss = 0.0
        absolute_errors = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                
                predictions = model(x_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item() * x_batch.size(0)
                
                # Mean Absolute Error in years
                abs_err = torch.abs(predictions - y_batch)
                absolute_errors.extend(abs_err.cpu().numpy().tolist())
                
        val_loss /= len(val_loader.dataset)
        mae = float(np.mean(absolute_errors))
        
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.2f} | Val Loss: {val_loss:.2f} | MAE: {mae:.2f} years")
        
        # Save progress
        TRAINING_STATUS["current_epoch"] = epoch
        TRAINING_STATUS["train_losses"].append(float(train_loss))
        TRAINING_STATUS["val_losses"].append(float(val_loss))
        TRAINING_STATUS["mae_losses"].append(mae)
        TRAINING_STATUS["message"] = f"Epoch {epoch}/{epochs} completed."
        update_status_file()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            torch.save(model.state_dict(), model_save_path)
            
    TRAINING_STATUS["status"] = "completed"
    TRAINING_STATUS["message"] = "Model training completed successfully! Best model saved."
    update_status_file()
    print("Training finished!")

if __name__ == "__main__":
    # Test training on synthetic data
    data_dir = "./data/synthetic"
    model_save_path = "./models/brain_age_model.pth"
    train_model(data_dir, model_save_path, epochs=3, batch_size=2)
