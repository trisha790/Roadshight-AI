# 🚧 RoadSight AI – Intelligent Road Damage Detection

An AI-powered road damage detection and severity analysis system built using **Python, YOLO, OpenCV, and Streamlit**.

RoadSight AI detects potholes in road images and videos, helping identify damaged road surfaces and assess their severity through computer vision.

## 📌 Project Overview

RoadSight AI uses a custom-trained YOLO object detection model to identify potholes and analyze road damage.

The application provides an interactive Streamlit dashboard where users can upload road images or videos for automated pothole detection and severity analysis.

## ✨ Key Features

- **Pothole Detection:** Detects potholes using a custom-trained YOLO model.
- **Image Analysis:** Processes uploaded road images.
- **Video Analysis:** Detects road damage in video footage.
- **Severity Analysis:** Evaluates detected potholes based on damage characteristics.
- **Visual Results:** Displays detection results with bounding boxes.
- **Interactive Dashboard:** User-friendly interface built with Streamlit.
- **Report Generation:** Generates detection reports.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| YOLO | Object detection |
| OpenCV | Image and video processing |
| Streamlit | Interactive dashboard |
| NumPy | Numerical operations |
| PyTorch | Deep learning framework |

## 📊 Model Performance

The custom-trained YOLO model achieved the following evaluation results:

| Metric | Score |
|---|---:|
| Precision | 78.79% |
| Recall | 77.23% |
| mAP@50 | 85.24% |
| mAP@50-95 | 53.74% |

## 📂 Project Structure

```text
RoadSight-AI/
│
├── app.py
├── detection.py
├── severity.py
├── vision_utils.py
├── report_generator.py
├── evaluate.py
├── train.py
├── requirements.txt
├── data.yaml
├── README.md
│
└── runs/
    └── detect/
        └── runs/
            └── roadsight_training/
                └── weights/
                    └── best.pt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/trisha790/Roadshight-AI.git
```

### 2. Navigate to the project directory

```bash
cd Roadshight-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Mac/Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🤖 Trained Model

The project uses custom-trained YOLO weights stored in:

```text
runs/detect/runs/roadsight_training/weights/best.pt
```

The training dataset is not included in this repository because of its large size.

## 🎯 Objective

The main objective of RoadSight AI is to demonstrate how computer vision and deep learning can assist in identifying road damage and support smarter road inspection and maintenance.

## 👩‍💻 Developer

**Trisha Patel**

B.Tech – Computer Science Engineering (AI & ML)

GitHub: [@trisha790](https://github.com/trisha790)

---

⭐ If you find this project interesting, consider giving the repository a star!
