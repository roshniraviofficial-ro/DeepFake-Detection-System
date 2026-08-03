import torch
import torch.nn as nn
import torch.optim as optim
from preprocess import load_data
from model import DeepFakeClassifier

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    train_loader, test_loader = load_data(batch_size=8)
    model = DeepFakeClassifier().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5  # Small sample dataset so 5 epochs is enough
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

    # Save trained model weights
    torch.save(model.state_dict(), 'deepfake_model.pth')
    print("Model trained and saved as 'deepfake_model.pth'!")

if __name__ == '__main__':
    train_model()