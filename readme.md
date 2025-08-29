# Healthcare Imaging AI 🩺📷

This project is about building a **deep learning model** that can classify chest X-ray images as either **Normal** or **Pneumonia**.  
It uses **transfer learning** with ResNet18 and also includes **Grad-CAM visualizations** to explain which parts of the X-ray the model focused on when making predictions.

⚠️ Note: This is a learning/demo project, not intended for real medical diagnosis.

---

## 🔍 Project Overview

- **Goal:** Detect pneumonia in chest X-rays using AI.
- **Approach:**
  - Used a **pretrained ResNet18** model (trained on ImageNet).
  - Replaced the final layer to output 2 classes: `Normal` and `Pneumonia`.
  - Froze backbone weights for faster training (fine-tuned only the final layer).
- **Explainability:** Implemented **Grad-CAM** to highlight lung regions that influenced predictions.

---

## 📂 Dataset

For the demo, I created a small dataset by uploading a few images manually into Colab.  
The folder structure looks like this:

- **Train set:** 5–10 images per class
- **Validation set:** 1–2 images per class
- **Test set:** 1–2 images per class

For real experiments, you can use the full [Kaggle Chest X-Ray dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

---

## ⚙️ Training Setup

- **Model:** ResNet18 (transfer learning)
- **Optimizer:** Adam (lr = 0.001)
- **Loss function:** CrossEntropyLoss
- **Batch size:** 8
- **Epochs:** 4 (demo training)
- **Device:** GPU (Colab CUDA)

---

## 📊 Results

- On the small demo dataset, the model was able to correctly classify test images.
- Accuracy depends on dataset size; with very few images it fluctuates.
- With the full Kaggle dataset and ~10 epochs, reported accuracies in literature are **~85–95%**.

### Example Prediction

### Example Grad-CAM Heatmap

The Grad-CAM visualization shows the lung areas the model used for decision-making:

![GradCAM Example](gradcam_example.png)

---

## 🚀 How to Run

1. Open the notebook in **Google Colab** → `Healthcare_Imaging_AI.ipynb`.
2. Run Step 1–4 to set up libraries and model.
3. Upload chest X-ray images into the folders (`train/`, `val/`, `test/`).
4. Run training cells (Step 7–9).
5. Test on your uploaded images.
6. Run Grad-CAM to see heatmaps.

---

## 📌 Future Improvements

- Train on the full Kaggle dataset with thousands of X-rays.
- Try deeper models (DenseNet121, EfficientNet).
- Use **data augmentation** to prevent overfitting.
- Add a **web app interface** (Streamlit/Gradio) for real-time prediction demo.

---

## 📁 Files in this Repo

- `Healthcare_Imaging_AI.ipynb` → Jupyter/Colab notebook with full pipeline
- `README.md` → This documentation
- `gradcam_example.png` → Example Grad-CAM heatmap
- `resnet18_pneumonia_demo.pth` → Saved model weights (optional)

---

## 🙋 Author

Made by **[BADAL]** as a deep learning practice project.  
Inspired by medical imaging applications and Kaggle datasets.
