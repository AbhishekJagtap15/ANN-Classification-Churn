# Bank Customer Churn Prediction (ANN)

A small neural network that predicts whether a bank customer is likely to leave the bank (churn). The model is trained in a Jupyter notebook and served through a Streamlit web app.

## Project structure

| File | Purpose |
|------|---------|
| `Churn_Modelling.csv` | Dataset: 10,000 bank customers with an `Exited` (churned) label |
| `expermients.ipynb` | Preprocessing, model training, and saving the model and encoders |
| `prediction.ipynb` | Example of loading the saved model and predicting for one customer |
| `app.py` | Streamlit web app for interactive predictions |
| `model.h5` | Trained Keras model |
| `label_encoder_gender.pkl` | Fitted `LabelEncoder` for `Gender` |
| `onehot_encoder_geography.pkl` | Fitted `OneHotEncoder` for `Geography` |
| `scaler.pkl` | Fitted `StandardScaler` for all input features |
| `logs/fit/` | TensorBoard training logs |
| `requirements.txt` | Python dependencies |

## Setup

Requires Python 3.9 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the web app

From inside this folder:

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (usually at http://localhost:8501). Fill in the customer details, and the page shows whether the customer is likely to leave or stay, along with the predicted probability.

> Use `streamlit run`, not `python app.py`. Running it with plain Python doesn't start the web page.

## How the model works

### Preprocessing

1. Drop identifier columns: `RowNumber`, `CustomerId`, `Surname`.
2. Encode `Gender` with a `LabelEncoder` (`Female` → 0, `Male` → 1).
3. One-hot encode `Geography` into `Geography_France`, `Geography_Germany`, `Geography_Spain`.
4. Split the data 80/20 into train and test sets (`random_state=42`).
5. Standardize all features with a `StandardScaler`.

The model expects these 12 features, in this order:

```
CreditScore, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard,
IsActiveMember, EstimatedSalary, Geography_France, Geography_Germany, Geography_Spain
```

### Network

| Layer | Units | Activation |
|-------|-------|------------|
| Dense (input) | 64 | ReLU |
| Dense | 32 | ReLU |
| Dense (output) | 1 | Sigmoid |

- Optimizer: Adam
- Loss: binary cross-entropy
- Training: up to 100 epochs, with `EarlyStopping` on `val_loss` (patience 5, best weights restored)

A predicted probability above 0.5 is reported as **likely to leave**.

## Retraining

Run every cell in `expermients.ipynb`. This regenerates `model.h5` and the three `.pkl` files that `app.py` loads.

To view the training curves:

```bash
tensorboard --logdir logs/fit
```

## Making predictions in code

`prediction.ipynb` shows the steps. Apply the same preprocessing as in training: label-encode `Gender`, one-hot encode `Geography`, put the columns in the order above, scale with `scaler.pkl`, then call `model.predict`.
