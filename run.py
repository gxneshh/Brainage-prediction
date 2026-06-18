import os
import sys
import glob

# Ensure we are running from the project root directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

def bootstrap():
    print("=" * 60)
    print("           NEURO-AGE ANALYZER SYSTEM BOOTSTRAP")
    print("=" * 60)
    
    # 1. Check directories
    data_dir = os.path.join(BASE_DIR, "data", "synthetic")
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 2. Check if synthetic dataset exists
    file_pattern = os.path.join(data_dir, "brain_age_*.nii.gz")
    existing_brains = glob.glob(file_pattern)
    print(f"[*] Checking dataset... Found {len(existing_brains)} pre-generated synthetic brains.")
    
    if len(existing_brains) < 10:
        print("[!] Dataset is empty or too small. Pre-generating 15 sample brains (ages 20-80)...")
        from backend.synthetic import generate_dataset
        generate_dataset(data_dir, num_samples=15)
        existing_brains = glob.glob(file_pattern)
        print(f"[+] Dataset pre-generation completed. {len(existing_brains)} brains ready.")
        
    # 3. Check if baseline model exists
    model_path = os.path.join(models_dir, "brain_age_model.pth")
    print(f"[*] Checking model state... Path: {model_path}")
    
    if not os.path.exists(model_path):
        print("[!] No pre-trained model found. Training a quick 3-epoch baseline model so predictions work immediately...")
        from backend.train import train_model
        # Train a very fast baseline
        train_model(data_dir, model_path, epochs=3, batch_size=4)
        print("[+] Baseline model training completed.")
    else:
        print("[*] Pre-trained model found. Ready for prediction.")
        
    # 4. Start FastAPI server via Uvicorn
    print("\n[*] Starting FastAPI server at http://127.0.0.1:8000...")
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    # If running directly, execute bootstrap
    bootstrap()
