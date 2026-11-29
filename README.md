# CropCare

CropCare is an explainable AI-powered plant disease detection and assistance system built using deep learning and computer vision.

It identifies five common tomato leaf diseases and distinguishes them from healthy leaves.

## Supported Categories

- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Healthy

## Features

- Plant disease classification
- Prediction confidence and class probabilities
- Disease information and management guidance
- Grad-CAM explainability
- Model evaluation and performance metrics

## Technologies

- Python
- PyTorch
- MobileNetV2 (Transfer Learning)
- Streamlit
- Scikit-learn
- Matplotlib

## Dataset

The project uses the PlantVillage dataset. Both raw and processed datasets are included in the repository.

Repo_Link: https://github.com/spMohanty/PlantVillage-Dataset.git

| Dataset Split | Images |
|---|---:|
| Training | 3,780 |
| Validation | 810 |
| Testing | 810 |
| Total | 5,400 |

## Setup and Installation

Clone or download the repository and open a terminal in the project root directory.

### 1. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal and upload a tomato leaf image.

The trained model checkpoint is already included in `models/best_model.pth`. No additional dataset download or model training is required to run the application.

## Model Evaluation

To evaluate the trained model on the test dataset:

```bash
python -m scripts.evaluate
```

## Model Training (Optional)

To train the model again using the existing processed dataset:

```bash
python -m scripts.train
```

## Limitations

The model supports only six tomato leaf categories. Predictions on unrelated images, unsupported diseases and real-world images may be inaccurate.

## Project Status

The core application is functional. Further improvements and real-world evaluation are planned.