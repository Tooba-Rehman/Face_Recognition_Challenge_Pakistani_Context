"""Fill in embed(), then run:
    python make_submission.py <group> <data_dir>
e.g. practice:  python make_submission.py group05 practice
     lab day:   python make_submission.py group05 lab_pack     -> upload group05.npz
<data_dir> must contain train/ and test/."""
import os, sys, numpy as np
from PIL import Image

def embed(img: Image.Image) -> np.ndarray:
    """TODO: return a 1-D float vector from YOUR model."""
    raise NotImplementedError

def run(folder):
    ids = sorted(os.listdir(folder))
    embs = [np.asarray(embed(Image.open(f"{folder}/{i}").convert("RGB")), dtype=np.float32) for i in ids]
    return np.array(ids), np.stack(embs)

if __name__ == "__main__":
    group, data = sys.argv[1], sys.argv[2]
    tr_ids, tr = run(f"{data}/train"); te_ids, te = run(f"{data}/test")
    np.savez(f"{group}.npz", train_ids=tr_ids, train_emb=tr, test_ids=te_ids, test_emb=te)
    print("saved", f"{group}.npz", tr.shape, te.shape)
