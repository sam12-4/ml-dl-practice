# Machine Learning & Deep Learning — Practice Projects

A hands-on learning repository covering **classical machine learning** (scikit-learn)
and **deep learning** (TensorFlow/Keras). The flagship project is an end-to-end
California housing price regressor; alongside it are smaller exercises that build up
the fundamentals of neural networks.

---

## Projects

### 1. California Housing Price Prediction (`main.py`)
An end-to-end regression pipeline that predicts the median house value for California
districts from the 1990 census data.

- **Stratified train/test split** on income categories to keep the test set representative.
- **Preprocessing pipeline** (`ColumnTransformer`):
  - numeric features → median imputation + standard scaling
  - categorical feature (`ocean_proximity`) → one-hot encoding
- **Model:** `RandomForestRegressor`.
- **Persistence:** the trained model and the fitted pipeline are saved with `joblib`,
  so the script trains on the first run and performs inference on subsequent runs.

### 2. MNIST Digit Classifier (`mnist_classifier.py`)
A simple fully-connected neural network that classifies handwritten digits (0–9).

- Architecture: `Flatten → Dense(128, ReLU) → Dense(10, Softmax)`
- Pixel normalisation, one-hot labels, Adam optimiser, categorical cross-entropy.
- Reaches ~97% test accuracy in 5 epochs.

### 3. MNIST Data Exploration (`mnist.py`)
Loads the MNIST dataset, prints its shape, and visualises the first ten training
images with their labels using Matplotlib.

### 4. Perceptron from Scratch (`perceptron.py`)
A single perceptron implemented with no ML libraries, demonstrating how weights, a
bias, and a step activation reproduce a logical **AND** gate.

---

## Project Structure

```
.
├── main.py               # California housing: train + inference pipeline
├── mnist_classifier.py   # MNIST: dense neural network classifier
├── mnist.py              # MNIST: dataset loading + visualisation
├── perceptron.py         # Perceptron implemented from scratch (AND gate)
├── housing.csv           # Source dataset (California 1990 census, 20,640 districts)
├── requirements.txt      # Python dependencies
├── experiments/          # Earlier iterations kept for reference
│   ├── main_old.py
│   ├── main_old_2.py
│   ├── training.py       # Preprocessing-pipeline-only exploration
│   └── practice.py       # Model comparison (Linear / Decision Tree / Random Forest)
└── README.md
```

> **Note:** trained artifacts (`*.pkl`) and generated CSVs (`input*.csv`, `output*.csv`)
> are intentionally **not** committed — they are produced when you run the scripts.
> See [.gitignore](.gitignore).

---

## Dataset

The California housing dataset (`housing.csv`) contains 20,640 districts with the
following columns:

| Column | Description |
| --- | --- |
| `longitude`, `latitude` | District location |
| `housing_median_age` | Median age of houses in the district |
| `total_rooms`, `total_bedrooms` | Room / bedroom counts |
| `population`, `households` | District population and household count |
| `median_income` | Median income (tens of thousands USD) |
| `ocean_proximity` | Categorical location relative to the ocean |
| `median_house_value` | **Target** — median house value (USD) |

---

## Getting Started

### Prerequisites
- Python **3.10–3.12** (TensorFlow does not yet ship wheels for 3.14).

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Usage

```bash
# California housing — first run trains and saves the model, second run runs inference
python main.py

# MNIST neural network classifier
python mnist_classifier.py

# MNIST visualisation
python mnist.py

# Perceptron AND gate
python perceptron.py
```

---

## What I Learned

- Building reproducible scikit-learn preprocessing pipelines with `ColumnTransformer`.
- Why stratified sampling matters for representative train/test splits.
- Comparing models with cross-validation (see `experiments/practice.py`).
- Persisting and reloading models for an offline train-then-infer workflow.
- The fundamentals of neural networks — from a hand-coded perceptron to a Keras
  classifier — and the standard preprocessing for image data.
