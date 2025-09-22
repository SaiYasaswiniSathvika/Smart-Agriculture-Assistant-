import os, shutil, random

# Paths
dataset_dir = "dataset/plantvillage/PlantVillage"   # go one level deeper
train_dir = "dataset/train"
valid_dir = "dataset/valid"
split_ratio = 0.8   # 80% train, 20% valid

# Create train/valid folders
os.makedirs(train_dir, exist_ok=True)
os.makedirs(valid_dir, exist_ok=True)

# Iterate through each class folder
for class_name in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    images = [img for img in os.listdir(class_path) if img.lower().endswith((".jpg", ".png", ".jpeg"))]
    random.shuffle(images)

    split_point = int(len(images) * split_ratio)
    train_imgs = images[:split_point]
    valid_imgs = images[split_point:]

    # create class folders inside train/ and valid/
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(valid_dir, class_name), exist_ok=True)

    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, class_name, img))
    for img in valid_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(valid_dir, class_name, img))

print("✅ Dataset split completed: train/ and valid/ folders created.")
