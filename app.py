import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
from model import DeepFakeClassifier

# Page Config
st.set_page_config(page_title="DeepFake Detector", page_icon="🔍", layout="centered")

st.title("🔍 DeepFake Detection System")
st.write("Upload an image to check whether it's **Real** or **Fake** using Deep Learning.")

# Load Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@st.cache_resource
def load_trained_model():
    model = DeepFakeClassifier().to(device)
    model.load_state_dict(torch.load('deepfake_model.pth', map_location=device))
    model.eval()
    return model

model = load_trained_model()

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

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button('Analyze Image'):
        with st.spinner('Analyzing image features...'):
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

                result = classes[predicted.item()]
                score = confidence.item() * 100

            st.write("---")
            if result == 'Real':
                st.success(f"### Result: **REAL** ({score:.2f}% Confidence)")
            else:
                st.error(f"### Result: **FAKE** ({score:.2f}% Confidence)")