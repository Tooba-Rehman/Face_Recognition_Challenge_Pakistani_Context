import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm
import argparse

# ================== Load Model ==================
print("Loading InsightFace buffalo_l model...")
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]  # Will fall back to CPU if needed
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded successfully!\n")

def embed(image_path):
    """
    Official embed function.
    Takes an image path and returns a 1D numpy embedding.
    Must never return None or NaN.
    """
    img = cv2.imread(image_path)
    if img is None:
        # Return a zero vector if image cannot be read (very rare)
        return np.zeros(512, dtype=np.float32)

    faces = app.get(img)
    
    if len(faces) == 0:
        # No face detected → return zero vector (safer than crashing)
        return np.zeros(512, dtype=np.float32)

    # Take the face with highest detection score
    face = max(faces, key=lambda x: x.det_score)
    emb = face.normed_embedding.astype(np.float32)
    
    # Safety check
    if np.isnan(emb).any():
        return np.zeros(512, dtype=np.float32)
        
    return emb

def process_folder(folder_path):
    """
    Process all images in a folder (train or test).
    Returns: ids (list), embeddings (numpy array)
    """
    ids = []
    embeddings = []

    # Get all image files
    files = sorted([f for f in os.listdir(folder_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])

    print(f"Processing {len(files)} images from {folder_path}...")

    for fname in tqdm(files):
        img_path = os.path.join(folder_path, fname)
        
        # ID is the filename without extension
        img_id = os.path.splitext(fname)[0]
        
        emb = embed(img_path)
        
        ids.append(img_id)
        embeddings.append(emb)

    embeddings = np.stack(embeddings).astype(np.float32)
    return ids, embeddings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, required=True, help="Path to train folder")
    parser.add_argument("--test_dir", type=str, required=True, help="Path to test folder")
    parser.add_argument("--output", type=str, default="submission.npz", help="Output .npz file")
    args = parser.parse_args()

    # Process train
    train_ids, train_emb = process_folder(args.train_dir)
    
    # Process test
    test_ids, test_emb = process_folder(args.test_dir)

    # Safety checks
    assert train_emb.shape[1] == test_emb.shape[1], "Embedding dimensions must match!"
    assert not np.isnan(train_emb).any(), "NaN found in train embeddings!"
    assert not np.isnan(test_emb).any(), "NaN found in test embeddings!"

    print("\n========== Summary ==========")
    print(f"Train images : {len(train_ids)}")
    print(f"Test images  : {len(test_ids)}")
    print(f"Embedding dim: {train_emb.shape[1]}")

    # Save in the required format
    np.savez(
        args.output,
        train_ids=np.array(train_ids),
        train_emb=train_emb,
        test_ids=np.array(test_ids),
        test_emb=test_emb
    )

    print(f"\nSaved → {args.output}")
    print("Submission file is ready!")

if __name__ == "__main__":
    main()
