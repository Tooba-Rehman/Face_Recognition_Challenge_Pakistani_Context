import os
import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# ================== Load Model ==================
print("Loading InsightFace model...")
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded!\n")

# ================== Load Gallery (Train Embeddings) ==================
with open("embeddings/train_embeddings.pkl", "rb") as f:
    train_emb = pickle.load(f)

# Create gallery: one average embedding per person
gallery_names = []
gallery_embeddings = []

for person, embs in train_emb.items():
    avg_emb = np.mean(embs, axis=0)
    gallery_names.append(person)
    gallery_embeddings.append(avg_emb)

gallery_embeddings = np.array(gallery_embeddings)
print(f"Gallery created with {len(gallery_names)} people\n")

# Threshold (from your earlier EER)
THRESHOLD = 0.17

def get_embedding(img):
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda x: x.det_score)
    return face.normed_embedding

def identify(image, top_k=3):
    query_emb = get_embedding(image)
    
    if query_emb is None:
        return "No face detected in the image.", []

    # Calculate similarity with all gallery embeddings
    similarities = cosine_similarity([query_emb], gallery_embeddings)[0]
    
    # Get top matches
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        name = gallery_names[idx]
        score = similarities[idx]
        results.append((name, float(score)))

    best_name, best_score = results[0]

    if best_score >= THRESHOLD:
        main_result = f"✅ Identified as: **{best_name}**\nSimilarity: {best_score:.4f}"
    else:
        main_result = f"❌ No confident match found\nBest match: {best_name} (Score: {best_score:.4f})"

    return main_result, results

# ================== Test with an image ==================
if __name__ == "__main__":
    # Example: Put any test image path here
    test_image_path = "dataset/test/some_person/some_image.jpg"  # Change this
    
    if os.path.exists(test_image_path):
        img = cv2.imread(test_image_path)
        result_text, top_matches = identify(img)
        
        print(result_text)
        print("\nTop Matches:")
        for i, (name, score) in enumerate(top_matches, 1):
            print(f"{i}. {name} → {score:.4f}")
    else:
        print("Please change the test_image_path to a real image.")
