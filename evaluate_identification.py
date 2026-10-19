import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ================== Load Embeddings ==================
with open("embeddings_identification/gallery_embeddings.pkl", "rb") as f:
    gallery_emb = pickle.load(f)

with open("embeddings_identification/probe_embeddings.pkl", "rb") as f:
    probe_emb = pickle.load(f)

print(f"Gallery people: {len(gallery_emb)}")
print(f"Probe people  : {len(probe_emb)}")

# ================== Create Gallery (average embedding per person) ==================
gallery_names = []
gallery_vectors = []

for person, embs in gallery_emb.items():
    avg = np.mean(embs, axis=0)
    gallery_names.append(person)
    gallery_vectors.append(avg)

gallery_vectors = np.array(gallery_vectors)
print(f"Gallery vectors created: {len(gallery_names)}")

# ================== Identification Evaluation ==================
correct_top1 = 0
correct_top3 = 0
correct_top5 = 0
total_queries = 0

THRESHOLD = 0.17

for person, embs in probe_emb.items():
    if person not in gallery_emb:
        continue  # skip if person not in gallery

    for query_emb in embs:
        total_queries += 1

        # Calculate similarities
        similarities = cosine_similarity([query_emb], gallery_vectors)[0]
        
        # Get ranked results
        ranked_indices = np.argsort(similarities)[::-1]
        ranked_names = [gallery_names[i] for i in ranked_indices]
        ranked_scores = similarities[ranked_indices]

        # Top-1
        if ranked_names[0] == person and ranked_scores[0] >= THRESHOLD:
            correct_top1 += 1

        # Top-3
        if person in ranked_names[:3]:
            correct_top3 += 1

        # Top-5
        if person in ranked_names[:5]:
            correct_top5 += 1

# ================== Results ==================
print("\n========== IDENTIFICATION RESULTS ==========")
print(f"Total Probe Queries     : {total_queries}")
print(f"Top-1 Accuracy          : {correct_top1 / total_queries * 100:.2f}%")
print(f"Top-3 Accuracy          : {correct_top3 / total_queries * 100:.2f}%")
print(f"Top-5 Accuracy          : {correct_top5 / total_queries * 100:.2f}%")
print(f"Threshold used          : {THRESHOLD}")
