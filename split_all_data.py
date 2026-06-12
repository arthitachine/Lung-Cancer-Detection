import os
import shutil
import random

# Source folders
datasets = [
   # "colon_image_sets",
  #  "lung_image_sets"
    "pneumonia_dataset"
]

# Destination
train_dir = "data/train"
val_dir = "data/val"

split_ratio = 0.8  # 80% train

for dataset in datasets:
    for category in os.listdir(dataset):
        category_path = os.path.join(dataset, category)

        # Create destination folders
        os.makedirs(os.path.join(train_dir, category), exist_ok=True)
        os.makedirs(os.path.join(val_dir, category), exist_ok=True)

        images = os.listdir(category_path)
        random.shuffle(images)

        split_index = int(len(images) * split_ratio)

        train_images = images[:split_index]
        val_images = images[split_index:]

        # Copy train images
        for img in train_images:
            src = os.path.join(category_path, img)
            dst = os.path.join(train_dir, category, img)
            shutil.copy(src, dst)

        # Copy val images
        for img in val_images:
            src = os.path.join(category_path, img)
            dst = os.path.join(val_dir, category, img)
            shutil.copy(src, dst)

#print("✅ Colon + Lung data split completed!")
print("✅ Pneumonia data split completed!")