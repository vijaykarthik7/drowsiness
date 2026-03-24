import os
import shutil
from sklearn.model_selection import train_test_split

source_dir = "dataset"
train_dir = "dataset/train"
test_dir = "dataset/test"

classes = ["drowsy", "non drowsy"]

# -------------------------------
# CREATE FOLDERS (IMPORTANT FIX)
# -------------------------------
for cls in classes:
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

# -------------------------------
# SPLIT DATA
# -------------------------------
for cls in classes:
    class_path = os.path.join(source_dir, cls)

    if not os.path.exists(class_path):
        print(f"❌ Folder not found: {class_path}")
        continue

    images = os.listdir(class_path)

    train_imgs, test_imgs = train_test_split(
        images, test_size=0.2, random_state=42
    )

    for img in train_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_dir, cls, img)
        shutil.copy(src, dst)

    for img in test_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(test_dir, cls, img)
        shutil.copy(src, dst)

print("✅ Dataset split completed successfully")