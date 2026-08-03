import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# Image Preprocessing & Normalization
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize images to 224x224
    transforms.ToTensor(),            # Convert images to PyTorch tensors
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize with ImageNet mean and std
])

# Folder Paths
TRAIN_DIR = 'dataset/train'
TEST_DIR = 'dataset/test'

def load_data(batch_size=32):
    train_dataset = ImageFolder(root=TRAIN_DIR, transform=transform)
    test_dataset = ImageFolder(root=TEST_DIR, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print("Dataset Loaded Successfully!")
    print(f"Classes found: {train_dataset.classes}")
    return train_loader, test_loader

if __name__ == "__main__":
    try:
        train_loader, test_loader = load_data()
    except Exception as e:
        print("Note: Add images inside fake and real folders before running!")