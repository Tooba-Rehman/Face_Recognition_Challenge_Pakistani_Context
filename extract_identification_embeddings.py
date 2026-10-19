import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm
import pickle

# ================== CONFIG ==================
DATASET_ROOT = "dataset_identification"
OUTPUT_DIR = "embeddings_identification"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading InsightFace model...")
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded!\n")

def get_embedding(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda x: x.det_score)
    return face.normed_embedding

def process_split(split_name):
    split_path = os.path.join(DATASET_ROOT, split_name)
    embeddings_dict = {}

    persons = [p for p in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, p))]
    print(f"Processing {split_name} → {len(persons)} people")

    for person in tqdm(persons, desc=split_name):
        person_folder = os.path.join(split_path, person)
        person_embeddings = []

        for img_name in os.listdir(person_folder):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                img_path = os.path.join(person_folder, img_name)
                emb = get_embedding(img_path)
                if emb is not None:
                    person_embeddings.append(emb)

        if len(person_embeddings) > 0:
            embeddings_dict[person] = np.array(person_embeddings)
        else:
            print(f"Warning: No face found for {person}")

    save_path = os.path.join(OUTPUT_DIR, f"{split_name}_embeddings.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(embeddings_dict, f)

    print(f"Saved → {save_path}\n")
    return embeddings_dict

if __name__ == "__main__":
    process_split("gallery")
    process_split("probe")
    print("All embeddings extracted successfully!")
