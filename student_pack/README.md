# Face Embedding Challenge
- `practice/train` and `practice/test`: 7 people to develop and check your model.
  Train images are named by person; test images have anonymous IDs. `practice_key.csv` gives the answers so you can self-check.
- On lab day you get `lab_pack/` You are graded on that.
- Goal: each test image's embedding should be closest (cosine) to the SAME person's train image.
- Edit `embed()` in `make_submission.py`, then run it on `benchmark dataset` and upload the `<group>.npz`.
- Format: train_ids, train_emb [N,D], test_ids, test_emb [N,D]; same D, no NaNs. Don't edit the ID arrays.
- Score = top-1 accuracy on the benchmark dataset (top-5 breaks ties).
