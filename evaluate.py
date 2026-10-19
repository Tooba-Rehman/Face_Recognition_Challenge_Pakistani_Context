import pickle
import numpy as np
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from itertools import combinations
import os

# ================== Load Embeddings ==================
with open("embeddings/train_embeddings.pkl", "rb") as f:
    train_emb = pickle.load(f)

with open("embeddings/val_embeddings.pkl", "rb") as f:
    val_emb = pickle.load(f)

with open("embeddings/test_embeddings.pkl", "rb") as f:
    test_emb = pickle.load(f)

print(f"Train people: {len(train_emb)}")
print(f"Val people  : {len(val_emb)}")
print(f"Test people : {len(test_emb)}")

# ================== Helper Functions ==================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_average_embedding(embeddings_list):
    return np.mean(embeddings_list, axis=0)

# ================== Create Gallery (from Train) ==================
gallery = {}
for person, embs in train_emb.items():
    gallery[person] = get_average_embedding(embs)

print(f"\nGallery created with {len(gallery)} identities")

# ================== Prepare Verification Pairs (from Test) ==================
# We will create genuine and impostor pairs from the test set

genuine_scores = []
impostor_scores = []

test_persons = list(test_emb.keys())

# Genuine pairs (same person)
for person, embs in test_emb.items():
    if len(embs) < 2:
        continue
    for e1, e2 in combinations(embs, 2):
        score = cosine_similarity(e1, e2)
        genuine_scores.append(score)

# Impostor pairs (different people)
for p1, p2 in combinations(test_persons, 2):
    emb1 = get_average_embedding(test_emb[p1])
    emb2 = get_average_embedding(test_emb[p2])
    score = cosine_similarity(emb1, emb2)
    impostor_scores.append(score)

genuine_scores = np.array(genuine_scores)
impostor_scores = np.array(impostor_scores)

print(f"Genuine pairs : {len(genuine_scores)}")
print(f"Impostor pairs: {len(impostor_scores)}")

# ================== Calculate Metrics ==================
y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
y_scores = np.concatenate([genuine_scores, impostor_scores])

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# EER
fnr = 1 - tpr
eer_idx = np.nanargmin(np.abs(fpr - fnr))
eer = fpr[eer_idx]
eer_threshold = thresholds[eer_idx]

print("\n========== RESULTS ==========")
print(f"EER (Equal Error Rate)     : {eer:.4f} ({eer*100:.2f}%)")
print(f"Best Threshold for EER     : {eer_threshold:.4f}")
print(f"ROC AUC                    : {roc_auc:.4f}")

# Using EER threshold
y_pred = (y_scores >= eer_threshold).astype(int)

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Accuracy                   : {acc:.4f}")
print(f"Precision                  : {prec:.4f}")
print(f"Recall                     : {rec:.4f}")
print(f"F1-Score                   : {f1:.4f}")

# FAR and FRR at EER threshold
far = fpr[eer_idx]
frr = fnr[eer_idx]
print(f"FAR at EER                 : {far:.4f}")
print(f"FRR at EER                 : {frr:.4f}")

# ================== Save ROC Curve ==================
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.scatter(far, 1-frr, color='red', s=100, label=f'EER = {eer:.3f}')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Accept Rate (FAR)')
plt.ylabel('True Accept Rate (1 - FRR)')
plt.title('ROC Curve - Pakistani Face Recognition')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig("roc_curve.png", dpi=300)
print("\nROC Curve saved as roc_curve.png")

print("\nEvaluation completed successfully!")
import pickle
import numpy as np
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from itertools import combinations
import os

# ================== Load Embeddings ==================
with open("embeddings/train_embeddings.pkl", "rb") as f:
    train_emb = pickle.load(f)

with open("embeddings/val_embeddings.pkl", "rb") as f:
    val_emb = pickle.load(f)

with open("embeddings/test_embeddings.pkl", "rb") as f:
    test_emb = pickle.load(f)

print(f"Train people: {len(train_emb)}")
print(f"Val people  : {len(val_emb)}")
print(f"Test people : {len(test_emb)}")

# ================== Helper Functions ==================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_average_embedding(embeddings_list):
    return np.mean(embeddings_list, axis=0)

# ================== Create Gallery (from Train) ==================
gallery = {}
for person, embs in train_emb.items():
    gallery[person] = get_average_embedding(embs)

print(f"\nGallery created with {len(gallery)} identities")

# ================== Prepare Verification Pairs (from Test) ==================
# We will create genuine and impostor pairs from the test set

genuine_scores = []
impostor_scores = []

test_persons = list(test_emb.keys())

# Genuine pairs (same person)
for person, embs in test_emb.items():
    if len(embs) < 2:
        continue
    for e1, e2 in combinations(embs, 2):
        score = cosine_similarity(e1, e2)
        genuine_scores.append(score)

# Impostor pairs (different people)
for p1, p2 in combinations(test_persons, 2):
    emb1 = get_average_embedding(test_emb[p1])
    emb2 = get_average_embedding(test_emb[p2])
    score = cosine_similarity(emb1, emb2)
    impostor_scores.append(score)

genuine_scores = np.array(genuine_scores)
impostor_scores = np.array(impostor_scores)

print(f"Genuine pairs : {len(genuine_scores)}")
print(f"Impostor pairs: {len(impostor_scores)}")

# ================== Calculate Metrics ==================
y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
y_scores = np.concatenate([genuine_scores, impostor_scores])

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# EER
fnr = 1 - tpr
eer_idx = np.nanargmin(np.abs(fpr - fnr))
eer = fpr[eer_idx]
eer_threshold = thresholds[eer_idx]

print("\n========== RESULTS ==========")
print(f"EER (Equal Error Rate)     : {eer:.4f} ({eer*100:.2f}%)")
print(f"Best Threshold for EER     : {eer_threshold:.4f}")
print(f"ROC AUC                    : {roc_auc:.4f}")

# Using EER threshold
y_pred = (y_scores >= eer_threshold).astype(int)

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Accuracy                   : {acc:.4f}")
print(f"Precision                  : {prec:.4f}")
print(f"Recall                     : {rec:.4f}")
print(f"F1-Score                   : {f1:.4f}")

# FAR and FRR at EER threshold
far = fpr[eer_idx]
frr = fnr[eer_idx]
print(f"FAR at EER                 : {far:.4f}")
print(f"FRR at EER                 : {frr:.4f}")

# ================== Save ROC Curve ==================
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.scatter(far, 1-frr, color='red', s=100, label=f'EER = {eer:.3f}')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Accept Rate (FAR)')
plt.ylabel('True Accept Rate (1 - FRR)')
plt.title('ROC Curve - Pakistani Face Recognition')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig("roc_curve.png", dpi=300)
print("\nROC Curve saved as roc_curve.png")

print("\nEvaluation completed successfully!")
import pickle
import numpy as np
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from itertools import combinations
import os

# ================== Load Embeddings ==================
with open("embeddings/train_embeddings.pkl", "rb") as f:
    train_emb = pickle.load(f)

with open("embeddings/val_embeddings.pkl", "rb") as f:
    val_emb = pickle.load(f)

with open("embeddings/test_embeddings.pkl", "rb") as f:
    test_emb = pickle.load(f)

print(f"Train people: {len(train_emb)}")
print(f"Val people  : {len(val_emb)}")
print(f"Test people : {len(test_emb)}")

# ================== Helper Functions ==================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_average_embedding(embeddings_list):
    return np.mean(embeddings_list, axis=0)

# ================== Create Gallery (from Train) ==================
gallery = {}
for person, embs in train_emb.items():
    gallery[person] = get_average_embedding(embs)

print(f"\nGallery created with {len(gallery)} identities")

# ================== Prepare Verification Pairs (from Test) ==================
# We will create genuine and impostor pairs from the test set

genuine_scores = []
impostor_scores = []

test_persons = list(test_emb.keys())

# Genuine pairs (same person)
for person, embs in test_emb.items():
    if len(embs) < 2:
        continue
    for e1, e2 in combinations(embs, 2):
        score = cosine_similarity(e1, e2)
        genuine_scores.append(score)

# Impostor pairs (different people)
for p1, p2 in combinations(test_persons, 2):
    emb1 = get_average_embedding(test_emb[p1])
    emb2 = get_average_embedding(test_emb[p2])
    score = cosine_similarity(emb1, emb2)
    impostor_scores.append(score)

genuine_scores = np.array(genuine_scores)
impostor_scores = np.array(impostor_scores)

print(f"Genuine pairs : {len(genuine_scores)}")
print(f"Impostor pairs: {len(impostor_scores)}")

# ================== Calculate Metrics ==================
y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
y_scores = np.concatenate([genuine_scores, impostor_scores])

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# EER
fnr = 1 - tpr
eer_idx = np.nanargmin(np.abs(fpr - fnr))
eer = fpr[eer_idx]
eer_threshold = thresholds[eer_idx]

print("\n========== RESULTS ==========")
print(f"EER (Equal Error Rate)     : {eer:.4f} ({eer*100:.2f}%)")
print(f"Best Threshold for EER     : {eer_threshold:.4f}")
print(f"ROC AUC                    : {roc_auc:.4f}")

# Using EER threshold
y_pred = (y_scores >= eer_threshold).astype(int)

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Accuracy                   : {acc:.4f}")
print(f"Precision                  : {prec:.4f}")
print(f"Recall                     : {rec:.4f}")
print(f"F1-Score                   : {f1:.4f}")

# FAR and FRR at EER threshold
far = fpr[eer_idx]
frr = fnr[eer_idx]
print(f"FAR at EER                 : {far:.4f}")
print(f"FRR at EER                 : {frr:.4f}")

# ================== Save ROC Curve ==================
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.scatter(far, 1-frr, color='red', s=100, label=f'EER = {eer:.3f}')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Accept Rate (FAR)')
plt.ylabel('True Accept Rate (1 - FRR)')
plt.title('ROC Curve - Pakistani Face Recognition')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig("roc_curve.png", dpi=300)
print("\nROC Curve saved as roc_curve.png")

print("\nEvaluation completed successfully!")

