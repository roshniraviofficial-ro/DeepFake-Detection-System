import torch
from PIL import Image
import torchvision.transforms as transforms
from model import DeepFakeClassifier

# Load Trained Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DeepFakeClassifier().to(device)
model.load_state_dict(torch.load('deepfake_model.pth', map_location=device))
model.eval()

# Image Preprocessing Setup
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

classes = ['Fake', 'Real']

def predict_image(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            result = classes[predicted.item()]
            score = confidence.item() * 100

            print(f"\n--- PREDICTION RESULT ---")
            print(f"File: {image_path}")
            print(f"Prediction: {result}")
            print(f"Confidence: {score:.2f}%")
            print("-------------------------\n")

    except Exception as e:
        print(f"Error testing image: {e}")

if __name__ == '__main__':
    # Test panna vendiya image path-a inge tharavum:
    test_image_path = 'dataset/test/fake/fake_9.jpg' 
    predict_image(test_image_path)