# 🔍 DeepFake Detection System

An end-to-end Deep Learning solution to detect DeepFake images using **PyTorch** and a user-friendly **Streamlit** web application.

---

## 📌 Project Overview
DeepFake technology creates highly realistic manipulated images. This project builds a custom Convolutional Neural Network (CNN) architecture to analyze facial feature patterns and classify images as either **REAL** or **FAKE** with confidence scores.

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.x
* **Deep Learning Framework:** PyTorch & Torchvision
* **Data Processing & Vision:** OpenCV, PIL, NumPy
* **Frontend UI:** Streamlit

---

## 📂 Project Structure
```text
DeepFake-Detection/
│── dataset/             # Train and Test dataset (Real/Fake)
│── venv/                # Virtual Environment
│── app.py               # Streamlit Web Application
│── model.py             # Custom CNN Architecture
│── predict.py           # Command-Line Prediction Script
│── preprocess.py        # Dataset Loading & Transformations
│── train.py             # Model Training Pipeline
└── requirements.txt     # Dependencies
