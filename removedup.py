import os
import hashlib

# -------- PATHS --------
train_dir = "dataset/train"
test_dir = "dataset/test"

# -------- FUNCTION TO GET HASH --------
def get_image_hash(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

# -------- STORE TRAIN HASHES --------
train_hashes = set()

for root, _, files in os.walk(train_dir):
    for file in files:
        path = os.path.join(root, file)
        try:
            train_hashes.add(get_image_hash(path))
        except:
            pass

# -------- REMOVE DUPLICATES FROM TEST --------
removed = 0

for root, _, files in os.walk(test_dir):
    for file in files:
        path = os.path.join(root, file)
        try:
            file_hash = get_image_hash(path)

            if file_hash in train_hashes:
                os.remove(path)
                removed += 1

        except:
            pass

print(f"\nRemoved {removed} duplicate images from test dataset.")