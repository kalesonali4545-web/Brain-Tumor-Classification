# 🧠 Brain Tumor Classification using Deep Learning

A deep learning-based medical imaging project designed to classify brain MRI scans into tumor categories using Transfer Learning architectures (*EfficientNet* and *VGG16*).

*Developed by:* Sonali Kale 

---

## 📌 Project Overview
Early and accurate detection of brain tumors from MRI scans is critical for effective treatment. This project compares two convolutional neural network (CNN) architectures—*EfficientNet* and *VGG16—with fine-tuning to achieve high classification accuracy, paired with an interactive **Streamlit* web application for real-time predictions.

---

## 🛠️ Tech Stack & Tools
- *Language:* Python 3.x
- *Deep Learning Frameworks:* TensorFlow / Keras
- *Models Used:* EfficientNetB7, VGG16 (Transfer Learning & Fine-Tuning)
- *Web Interface:* Streamlit
- *Data Processing & Visualization:* NumPy, Pandas, Matplotlib, Scikit-learn

---

## 📂 Repository Structure
- FF_EfficientNet_Model_Brain_Tumor_Classification_Final_+_Model_Creation_and_Fine_Tuning.ipynb – Training, fine-tuning, and evaluation notebook for the EfficientNet model.
- FF_VGG16_Model_Brain_Tumor_Classification_+_Model_Creation_and_Fine_Tuning.ipynb – Training, fine-tuning, and evaluation notebook for the VGG16 model.
- WebApp/ – Streamlit web application source files for running predictions.
- README-images/ – Visual assets and sample outputs.

---

## 🚀 How to Run Locally
1. Clone this repository:
   bash
   git clone https://github.com
   
2. Install the required dependencies:
   bash
   pip install tensorflow streamlit numpy pillow matplotlib scikit-learn
   
3. Run the Streamlit web app:
   bash
   streamlit run WebApp/app.py
   
