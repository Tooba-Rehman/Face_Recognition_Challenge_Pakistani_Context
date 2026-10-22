import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import os

# ================== Load your submission ==================
data = np.load("practice_submission.npz")
train_ids = data["train_ids"]
train_emb = data["train_emb"]
test_ids  = data["test_ids"]
test_emb  = data["test_emb"]

print(f"Train images: {len(train_ids)}")
print(f"Test images : {len(test_ids)}")
print(f"Embedding dim: {train_emb.shape[1]}\n")

# ================== Load the practice key ==================
key = pd.read_csv("student_pack/practice_key.csv")
print("Key columns:", list(key.columns))
print(key.head())
print()

# ================== Calculate Top-1 Accuracy ==================
# Create mapping: remove .jpg from key so it matches our test_ids
key_dict = {}
for _, row in key.iterrows():
    test_id_clean = str(row["test_id"]).replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
    person = str(row["person"])
    key_dict[test_id_clean] = person

correct = 0
total = 0

print("Results per test image:")
print("-" * 70)

for i, test_id in enumerate(test_ids):
    test_id_str = str(test_id)
    
    if test_id_str not in key_dict:
        print(f"❌ {test_id_str}: Not found in key")
        continue

    true_person = key_dict[test_id_str]
    
    # Calculate similarities
    sims = cosine_similarity([test_emb[i]], train_emb)[0]
    best_idx = np.argmax(sims)
    predicted_person = str(train_ids[best_idx])
    best_score = sims[best_idx]

    is_correct = (predicted_person == true_person)
    if is_correct:
        correct += 1
    total += 1

    status = "✅" if is_correct else "❌"
    print(f"{status} Test: {test_id_str:12} | True: {true_person:25} | Pred: {predicted_person:25} | Score: {best_score:.4f}")

print("-" * 70)
if total > 0:
    print(f"\nTop-1 Accuracy: {correct}/{total} = {correct/total*100:.2f}%")
else:
    print("\nNo matches found. Please check IDs.")
