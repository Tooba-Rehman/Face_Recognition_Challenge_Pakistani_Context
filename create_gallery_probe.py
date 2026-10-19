import os
import shutil
import random
from tqdm import tqdm

# ================== CONFIG ==================
SOURCE_DIR = "dataset/all_people"               # Your folder with 104 people
OUTPUT_DIR = "dataset_identification"
GALLERY_DIR = os.path.join(OUTPUT_DIR, "gallery")
PROBE_DIR = os.path.join(OUTPUT_DIR, "probe")

# How many images to put in Gallery for each person
MIN_GALLERY = 5
MAX_GALLERY = 8

os.makedirs(GALLERY_DIR, exist_ok=True)
os.makedirs(PROBE_DIR, exist_ok=True)

random.seed(42)  # for reproducibility

people = [p for p in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, p))]
print(f"Total people found: {len(people)}\n")

for person in tqdm(people, desc="Processing"):
    person_path = os.path.join(SOURCE_DIR, person)
    
    # Get all image files
    images = [f for f in os.listdir(person_path) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    
    if len(images) < 4:
        print(f"Skipping {person} (only {len(images)} images)")
        continue

    random.shuffle(images)

    # Decide how many images go to gallery
    num_gallery = min(MAX_GALLERY, max(MIN_GALLERY, len(images) // 2))
    
    gallery_images = images[:num_gallery]
    probe_images = images[num_gallery:]

    # Create folders
    gallery_person_dir = os.path.join(GALLERY_DIR, person)
    probe_person_dir = os.path.join(PROBE_DIR, person)
    os.makedirs(gallery_person_dir, exist_ok=True)
    os.makedirs(probe_person_dir, exist_ok=True)

    # Copy images
    for img in gallery_images:
        shutil.copy(os.path.join(person_path, img), os.path.join(gallery_person_dir, img))
    
    for img in probe_images:
        shutil.copy(os.path.join(person_path, img), os.path.join(probe_person_dir, img))

print("\nDone!")
print(f"Gallery created at: {GALLERY_DIR}")
print(f"Probe created at  : {PROBE_DIR}")
