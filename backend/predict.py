import os
import io
import torch
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from backend.model import BrainAge3DCNN

def load_trained_model(model_path: str, device: torch.device) -> BrainAge3DCNN:
    """Loads the trained 3D CNN model from disk."""
    model = BrainAge3DCNN()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model loaded successfully from {model_path}")
    else:
        print(f"Warning: Trained model not found at {model_path}. Running with random weights.")
    model.to(device)
    model.eval()
    return model

def predict_brain_age_with_saliency(file_path: str, model: BrainAge3DCNN, device: torch.device):
    """
    Loads an MRI volume, runs prediction, and computes a 3D saliency map.
    Returns:
        volume: 3D numpy array of the normalized MRI scan
        predicted_age: float prediction of the model
        saliency_map: 3D numpy array of the gradient-based saliency
    """
    # 1. Load MRI volume
    img = nib.load(file_path)
    volume = img.get_fdata().astype(np.float32)
    
    # Normalize volume to [0, 1]
    if volume.max() > 0:
        volume_norm = volume / volume.max()
    else:
        volume_norm = volume.copy()
        
    # Prepare input tensor: shape (1, 1, D, H, W)
    input_tensor = torch.tensor(volume_norm).unsqueeze(0).unsqueeze(0).to(device)
    
    # Enable gradient computation on the input tensor for Saliency Map
    input_tensor.requires_grad = True
    
    # 2. Forward pass
    model.zero_grad()
    predicted_age_tensor = model(input_tensor)
    predicted_age = float(predicted_age_tensor.item())
    
    # 3. Backward pass to get gradients w.r.t input volume
    predicted_age_tensor.backward()
    
    # Extract gradients and take absolute value
    gradients = input_tensor.grad.squeeze().cpu().numpy()
    saliency_map = np.abs(gradients)
    
    # Normalize saliency map
    if saliency_map.max() > 0:
        saliency_map = saliency_map / saliency_map.max()
        
    return volume_norm, predicted_age, saliency_map

def render_slice_to_png(volume: np.ndarray, saliency: np.ndarray, axis: str, slice_idx: int, overlay: bool = False, alpha: float = 0.5) -> bytes:
    """
    Renders a 2D slice from a 3D MRI volume as a PNG image stream.
    Supports overlaying the saliency map.
    """
    # Clamp slice index to valid bounds
    dim_size = volume.shape[0] if axis == 'sagittal' else (volume.shape[1] if axis == 'coronal' else volume.shape[2])
    slice_idx = max(0, min(slice_idx, dim_size - 1))
    
    # Extract the 2D slice along the requested axis
    if axis == 'sagittal':
        brain_slice = volume[slice_idx, :, :]
        saliency_slice = saliency[slice_idx, :, :]
    elif axis == 'coronal':
        brain_slice = volume[:, slice_idx, :]
        saliency_slice = saliency[:, slice_idx, :]
    else: # axial
        brain_slice = volume[:, :, slice_idx]
        saliency_slice = saliency[:, :, slice_idx]
        
    # Standard medical display: rotate 90 degrees to make superior/anterior point upwards
    # Slices are (X, Y, Z).
    # Axial (X, Y) -> rotate 90
    # Coronal (X, Z) -> rotate 90
    # Sagittal (Y, Z) -> rotate 90
    brain_slice = np.rot90(brain_slice)
    saliency_slice = np.rot90(saliency_slice)
    
    # Create the figure
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    fig.patch.set_facecolor('#0b0f19')  # Match dark page background
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    
    # Display the grey-scale anatomical brain slice
    ax.imshow(brain_slice, cmap='gray', vmin=0, vmax=1)
    
    # If requested and saliency has values, overlay the colored heatmap
    if overlay and saliency_slice.max() > 0:
        # Create a mask to only overlay saliency above a threshold (to avoid highlighting dark background noise)
        threshold = 0.12
        mask = saliency_slice > threshold
        
        # Colorize the saliency slice using 'jet' or 'hot' colormap
        cmap = plt.get_cmap('jet')
        saliency_rgba = cmap(saliency_slice)
        
        # Set alpha channel based on mask and user alpha preference
        saliency_rgba[..., 3] = np.where(mask, alpha, 0.0)
        
        ax.imshow(saliency_rgba)
        
    # Save the figure to a bytes stream
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    buf.seek(0)
    return buf.getvalue()

def cache_prediction_result(cache_dir: str, session_id: str, volume: np.ndarray, saliency: np.ndarray):
    """Caches the 3D volume and saliency arrays as a compressed .npz file."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{session_id}.npz")
    np.savez_compressed(cache_path, volume=volume, saliency=saliency)

def load_cached_prediction(cache_dir: str, session_id: str):
    """Loads cached 3D volume and saliency arrays."""
    cache_path = os.path.join(cache_dir, f"{session_id}.npz")
    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return data['volume'], data['saliency']
    return None, None
