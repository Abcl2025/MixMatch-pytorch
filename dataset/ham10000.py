import numpy as np
import pandas as pd
from PIL import Image
import os
import torchvision.transforms as transforms
import torch
from torch.utils.data import Dataset, DataLoader

class TransformTwice:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, inp):
        out1 = self.transform(inp)
        out2 = self.transform(inp)
        return out1, out2

# ImageNet normalization stats (adapt for HAM10000 if computing dataset-specific)
imagenet_mean = (0.485, 0.456, 0.406)
imagenet_std = (0.229, 0.224, 0.225)

def get_ham10000(root, n_labeled, transform_train=None, transform_val=None, download=False):
    """
    Loads and splits HAM10000 for SSL.
    Args:
        root: Path to HAM10000/ (with images/ and metadata.csv).
        n_labeled: Total labeled samples (balanced across 7 classes).
        transform_train: Augmentation for training (strong).
        transform_val: Weak transform for val/test.
    Returns:
        train_labeled_dataset, train_unlabeled_dataset, val_dataset, test_dataset
    """
    if download:
        raise NotImplementedError("Manual download from ISIC Archive required.")
    
    metadata_path = os.path.join(root, 'HAM10000_metadata.csv')
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found at {metadata_path}. Download from ISIC.")
    
    # Load metadata
    df = pd.read_csv(metadata_path)
    df['image_path'] = df['image_id'].apply(lambda x: os.path.join(root, 'HAM10000_images', f"{x}.jpg"))
    df = df[df['image_path'].apply(os.path.exists)]  # Filter missing images
    labels = df['dx'].map({'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}).values
    image_paths = df['image_path'].values
    
    # Split indices (per-class balanced)
    train_labeled_idxs, train_unlabeled_idxs, val_idxs, test_idxs = train_val_test_split(labels, int(n_labeled / 7))
    
    # Datasets
    train_labeled_dataset = HAM10000_labeled(image_paths, labels, train_labeled_idxs, transform=transform_train)
    train_unlabeled_dataset = HAM10000_unlabeled(image_paths, train_unlabeled_idxs, transform=TransformTwice(transform_train))
    val_dataset = HAM10000_labeled(image_paths, labels, val_idxs, transform=transform_val)
    test_dataset = HAM10000_labeled(image_paths, labels, test_idxs, transform=transform_val)
    
    print(f"#Labeled: {len(train_labeled_idxs)} #Unlabeled: {len(train_unlabeled_idxs)} #Val: {len(val_idxs)} #Test: {len(test_idxs)}")
    return train_labeled_dataset, train_unlabeled_dataset, val_dataset, test_dataset

def train_val_test_split(labels, n_labeled_per_class):
    """
    Per-class split: labeled (balanced), unlabeled, val (500/class or min avail), test (20% of remaining).
    Adapt for imbalance/small classes.
    """
    labels = np.array(labels)
    train_labeled_idxs = []
    train_unlabeled_idxs = []
    val_idxs = []
    test_idxs = []
    class_counts = {i: np.sum(labels == i) for i in range(7)}
    
    for i in range(7):
        idxs = np.where(labels == i)[0]
        np.random.shuffle(idxs)
        n_per_class = min(n_labeled_per_class, len(idxs))
        train_labeled_idxs.extend(idxs[:n_per_class])
        
        remaining = idxs[n_per_class:]
        n_val = min(500, len(remaining) // 5)  # ~20% for val, capped
        val_idxs.extend(remaining[:n_val])
        
        test_remaining = remaining[n_val:]
        n_test = len(test_remaining) // 5  # 20% test from rest
        test_idxs.extend(test_remaining[:n_test])
        train_unlabeled_idxs.extend(test_remaining[n_test:])
    
    np.random.shuffle(train_labeled_idxs)
    np.random.shuffle(train_unlabeled_idxs)
    np.random.shuffle(val_idxs)
    np.random.shuffle(test_idxs)
    
    return train_labeled_idxs, train_unlabeled_idxs, val_idxs, test_idxs

# Default transforms (customize as needed)
def get_transform_train():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Medical-specific
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

def get_transform_val():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

class HAM10000_labeled(Dataset):
    def __init__(self, image_paths, labels, indices=None, transform=None):
        self.image_paths = np.array(image_paths)
        self.labels = np.array(labels)
        if indices is not None:
            self.image_paths = self.image_paths[indices]
            self.labels = self.labels[indices]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = Image.open(img_path).convert('RGB')
        target = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, target

class HAM10000_unlabeled(HAM10000_labeled):
    def __init__(self, image_paths, indices, transform=None):
        super().__init__(image_paths, np.zeros(len(indices)), indices, transform)
        self.labels = np.array([-1 for _ in range(len(indices))])  # Pseudo-labels later

# Utility for noise handling (Section 3.2.4): Filter low-confidence in metadata
def filter_noise_metadata(df, confidence_threshold=0.9):
    # Assume 'dx_type' indicates certainty; customize based on annotations
    df = df[df['dx_type'] != 'histo']  # Example: exclude histo-confirmed if noisy
    return df[df['age'].notna()]  # Basic noise filter