# 🌊 Geospatial AI: Water Body Extraction from Remote Sensing Images

![Dashboard Preview](https://via.placeholder.com/800x400.png?text=Streamlit+Dashboard+Preview) 
*(Note: Replace the image above with an actual screenshot of your Streamlit app!)*

## 📖 Project Overview
Welcome to the Water Body Segmentation project! This repository contains a complete, end-to-end Deep Learning pipeline designed to automatically detect and extract water bodies (like lakes, rivers, and oceans) from satellite and aerial imagery. 

It features a custom-trained AI model, robust evaluation metrics, and a beautiful, interactive web dashboard built with Streamlit.

---

## 🎯 The Problem Statement
Tracking changes in water bodies is critical for environmental monitoring, flood prediction, urban planning, and climate change analysis. Historically, mapping water from satellite images was a tedious, manual process requiring human experts to trace boundaries by hand. 

**Our Solution:** We leverage state-of-the-art Artificial Intelligence to automate this process. By feeding a satellite image into our model, it can instantly and accurately highlight exactly where the water is, saving countless hours of manual labor.

---

## 🧠 Core Concepts (Beginner Friendly)

### What is Semantic Segmentation?
Unlike standard image classification (which just says "There is water somewhere in this image"), **Semantic Segmentation** is the process of classifying *every single pixel* in an image. 
Our AI looks at a satellite image and assigns one of two labels to every single pixel:
*   `0` = Land / Background
*   `1` = Water

### How does the U-Net Architecture work?
To perform this pixel-perfect segmentation, we use a famous Deep Learning architecture called **U-Net** (named because its diagram looks like the letter "U"). It has three main parts:
1.  **The Encoder:** It acts like a funnel. It shrinks the image down while extracting complex features (identifying *what* is in the image, like the texture or color of water). We use a pre-trained **ResNet34** for this.
2.  **The Decoder:** It acts like a reverse-funnel. It takes those compressed features and blows them back up to the original image size (identifying exactly *where* the water is).
3.  **Skip Connections:** These act as shortcuts. They carry high-resolution details from the Encoder directly to the Decoder, allowing the model to draw crisp, highly accurate borders around the lakes and rivers.

---

## 📁 Project Structure
Here is how the project is organized:

```text
water-body-segmentation-project/
│
├── dataset/            # 📂 Place your training data here (images & masks)
├── models/             # 📂 Saved AI model weights (.pth files)
├── notebooks/          # 📂 Space for Jupyter EDA notebooks
├── outputs/            # 📂 Saved inference visualizations
│
├── app.py              # 🖥️ The Streamlit Web Dashboard
├── data_loader.py      # 📦 Handles loading, resizing, and data augmentation
├── metrics.py          # 🧮 Calculates IoU, Dice, Precision, and Recall
├── model.py            # 🧠 Initializes the U-Net architecture
├── predict.py          # 🔮 Standalone script to run predictions
├── train.py            # 🚀 The main Training & Validation loop
├── visualize.py        # 🎨 Matplotlib utilities for presentation graphs
│
├── requirements.txt    # 🛠️ Python dependencies
└── README.md           # 📖 You are reading this!
```

---

## 🛠️ Setup Instructions

**1. Clone the repository and navigate into it:**
*(If you downloaded the ZIP, simply extract it and open your terminal inside the folder).*

**2. Create a Virtual Environment (Highly Recommended):**
This keeps the project dependencies isolated from the rest of your computer.
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

**3. Install Dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🚀 Training Instructions

**1. Prepare your Dataset:**
Place your images and binary masks into the `dataset/` directory following this exact structure:
```text
dataset/
    train/
        images/   (e.g., img_01.jpg)
        masks/    (e.g., img_01.jpg)
    val/
        images/
        masks/
```
*(Ensure the mask has the exact same filename as its corresponding image).*

**2. Start the Training Pipeline:**
```bash
python train.py
```
This script will automatically apply data augmentation, calculate advanced metrics (IoU, Dice), show a progress bar, and save the best-performing model to `models/water_segmentation_model.pth`.

---

## 🖥️ Dashboard Execution Steps

Don't want to mess with the terminal for predictions? Use the web dashboard!

1. Make sure your virtual environment is activated.
2. Run the following command:
```bash
streamlit run app.py
```
3. Your web browser will open automatically.
4. Drag and drop any satellite image into the upload box.
5. Click **"Extract Water Bodies"**.
6. View the side-by-side comparison, check the exact water percentage, and click the **Download** button to save your extracted binary mask!

---

## 🔭 Future Scope
While this framework is highly robust, there is always room for expansion! Future iterations of this project could include:
*   **Multi-class Segmentation:** Expanding the AI to detect Water, Forest, Urban areas, and Agriculture simultaneously.
*   **Larger Encoders:** Upgrading the `ResNet34` encoder to `EfficientNet` or `ResNet101` for even higher accuracy boundaries.
*   **Cloud Deployment:** Hosting the Streamlit dashboard on AWS, Google Cloud, or Streamlit Community Cloud so anyone in the world can use it via a URL.
*   **Geospatial Metadata:** Adding support for `.tif` files with built-in coordinates (GeoTIFFs) so the masks can be directly imported into QGIS or ArcGIS.
