import os
import uuid
import numpy as np
import nibabel as nib

def generate_synthetic_brain(age: float, grid_size: int = 64) -> np.ndarray:
    """
    Generates a synthetic 3D brain MRI scan of size (grid_size, grid_size, grid_size).
    Simulates age-related features:
      - Ventricle expansion (ventricles grow with age).
      - Cortical thinning (grey matter cortex shrinks with age).
      - White matter volume reduction.
    """
    # 1. Create coordinate grid
    x = np.linspace(-grid_size/2, grid_size/2, grid_size)
    y = np.linspace(-grid_size/2, grid_size/2, grid_size)
    z = np.linspace(-grid_size/2, grid_size/2, grid_size)
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    
    # Distance from center
    dist_from_center = np.sqrt(xv**2 + yv**2 + zv**2)
    
    # 2. Define anatomy boundaries based on age
    # Healthy baseline at age 20:
    # Outer brain radius (skull/cortex boundary)
    brain_radius = grid_size * 0.40
    
    # Cortex thickness decreases with age (simulating atrophy)
    # Range of age: 20 to 80
    cortex_thickness = max(1.5, 4.5 - 0.04 * (age - 20))
    inner_brain_radius = brain_radius - cortex_thickness
    
    # Ventricles (fluid-filled cavities in the center)
    # They expand significantly with age (hydrocephalus ex vacuo)
    ventricle_x_radius = 2.5 + 0.08 * (age - 20)
    ventricle_y_radius = 5.0 + 0.15 * (age - 20)
    ventricle_z_radius = 3.5 + 0.10 * (age - 20)
    
    # Initialize volume (0 is empty space/air outside head)
    # We will simulate:
    # 0.0: Air
    # 0.1: CSF (fluid surrounding brain and in ventricles)
    # 0.6: Grey Matter (cortex)
    # 0.8: White Matter (inner brain)
    volume = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    
    # Skull/Scalp simulation (outer shell for realism)
    skull_outer = grid_size * 0.45
    skull_inner = grid_size * 0.43
    volume[(dist_from_center <= skull_outer) & (dist_from_center > skull_inner)] = 0.5
    
    # CSF space around brain
    volume[dist_from_center <= skull_inner] = 0.1
    
    # Grey Matter (Cortex)
    volume[dist_from_center <= brain_radius] = 0.6
    
    # White Matter (Inner Brain)
    volume[dist_from_center <= inner_brain_radius] = 0.8
    
    # Ventricles: Two lateral ventricles near the center
    # Left Ventricle (centered at x = -4)
    l_vent = (
        ((xv + 4.5)**2) / (ventricle_x_radius**2) +
        ((yv)**2) / (ventricle_y_radius**2) +
        ((zv)**2) / (ventricle_z_radius**2)
    )
    # Right Ventricle (centered at x = +4)
    r_vent = (
        ((xv - 4.5)**2) / (ventricle_x_radius**2) +
        ((yv)**2) / (ventricle_y_radius**2) +
        ((zv)**2) / (ventricle_z_radius**2)
    )
    
    # Set ventricle voxels to CSF intensity
    volume[(l_vent <= 1.0) | (r_vent <= 1.0)] = 0.12
    
    # 3. Add background structures / Deep Grey Matter
    # Thalamus / Basal Ganglia (modeled as central ellipses with intermediate intensity)
    thalamus_l = ((xv + 3.0)**2)/16 + ((yv + 2.0)**2)/25 + ((zv + 1.0)**2)/16
    thalamus_r = ((xv - 3.0)**2)/16 + ((yv + 2.0)**2)/25 + ((zv + 1.0)**2)/16
    volume[(thalamus_l <= 1.0) | (thalamus_r <= 1.0)] = 0.58
    
    # 4. Blur slightly to simulate MRI scan resolution and partial volume effect
    # We can do a simple 3D box filter
    blurred = volume.copy()
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                # Shift and add
                blurred += np.roll(np.roll(np.roll(volume, dx, axis=0), dy, axis=1), dz, axis=2) * 0.01
    volume = blurred / (1.0 + 26 * 0.01)
    
    # 5. Add Gaussian noise
    noise = np.random.normal(0.0, 0.035, volume.shape).astype(np.float32)
    volume += noise
    
    # Clamp values to [0.0, 1.0]
    volume = np.clip(volume, 0.0, 1.0)
    
    return volume

def save_brain_nifti(volume: np.ndarray, file_path: str):
    """
    Saves a 3D numpy volume as a NIfTI file.
    """
    # Create an identity affine matrix
    affine = np.eye(4)
    # Set voxel sizes to 1mm x 1mm x 1mm (approx)
    affine[0, 0] = 1.5
    affine[1, 1] = 1.5
    affine[2, 2] = 1.5
    
    img = nib.Nifti1Image(volume, affine)
    nib.save(img, file_path)

def generate_dataset(data_dir: str, num_samples: int = 40) -> list:
    """
    Generates a set of synthetic MRI images representing ages from 20 to 80.
    Returns a list of tuples (file_path, age).
    """
    os.makedirs(data_dir, exist_ok=True)
    samples = []
    
    # Generate ages uniformly between 20 and 80
    np.random.seed(42)  # For reproducible dataset ages
    ages = np.linspace(20, 80, num_samples)
    # Add slight random perturbation to ages
    ages = ages + np.random.uniform(-2, 2, size=num_samples)
    ages = np.clip(ages, 20.0, 80.0)
    
    print(f"Generating synthetic dataset of {num_samples} brains...")
    for idx, age in enumerate(ages):
        brain_id = str(uuid.uuid4())[:8]
        filename = f"brain_age_{int(age)}_{brain_id}.nii.gz"
        file_path = os.path.join(data_dir, filename)
        
        volume = generate_synthetic_brain(age)
        save_brain_nifti(volume, file_path)
        samples.append((file_path, float(age)))
        
        if (idx + 1) % 10 == 0:
            print(f"Generated {idx + 1}/{num_samples} samples.")
            
    return samples

if __name__ == "__main__":
    # Test generation
    test_dir = "./data/synthetic_test"
    generate_dataset(test_dir, num_samples=5)
    print("Done!")
