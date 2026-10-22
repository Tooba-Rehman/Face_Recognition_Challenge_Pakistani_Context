# TechFest Face Recognition Challenge: Pakistani Context
### Nemo’s Deep Dive – Round 2
**Team:** [Your Team Name]  
**Institution:** Department of CS&IT, NED University of Engineering & Technology

---

## Overview

This project implements a complete face recognition pipeline optimized for Pakistani faces.  
We use a strong pretrained model (InsightFace buffalo_l) and focus on robust embedding extraction for both verification and identification tasks.

The final submission for the official evaluation follows the required format:
- Extract embeddings for all train and test images
- Save results in `.npz` format (`train_ids`, `train_emb`, `test_ids`, `test_emb`)
- Scoring is based on **Top-1 Accuracy** using cosine similarity

---

## Model Used

- **Model:** InsightFace – `buffalo_l`
- **Embedding Dimension:** 512
- **Similarity Metric:** Cosine Similarity
- **Face Detection + Alignment:** Built-in RetinaFace + landmark alignment (from InsightFace)

---

## Pipeline

1. Face Detection
2. Face Alignment & Cropping
3. Embedding Extraction (512-d normalized vectors)
4. Matching using Cosine Similarity
5. Top-1 Identification

---

## Dataset

We collected a custom dataset of **Pakistani faces** with the following characteristics:

- Total identities: ~102
- Images per person: 8–15
- Diversity included:
  - Different age groups, genders, and skin tones
  - Head coverings (hijab, dupatta, cap, turban)
  - Glasses, facial hair, masks
  - Varied lighting and mobile-quality images

**Consent** was obtained from all participants.  
The dataset was used for understanding real-world challenges and for internal evaluation.

---

## Official Submission

### How to generate the submission file

```bash
python make_submission.py \
  --train_dir <path_to_train> \
  --test_dir <path_to_test> \
  --output <TeamName>.npz