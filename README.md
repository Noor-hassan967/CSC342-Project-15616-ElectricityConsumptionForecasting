# Electricity Consumption Forecasting with LSTM

Forecasts hourly electricity use for the next 1 to 12 hours from the last 24 hours.

**Live app:** [electricity-forecast-15616.streamlit.app](https://electricity-forecast-15616.streamlit.app)

| | |
|---|---|
| **Student** | Muhammad Noor ul Hassan |
| **Registration No.** | 15616 |
| **Course** | CSC-342(L) Artificial Neural Networks and Deep Learning |
| **University** | City University of Science and Information Technology, Peshawar |

![Forecast page of the app](screenshots/application.png)

## Problem
Electricity is hard to store in large amounts, so power companies must know how much people will need. If they produce too little there are shortages, and if they produce too much it is wasted. This project uses an LSTM neural network to forecast the next hours.

## Dataset
- **Source:** [Hourly Energy Consumption, Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- **File:** `PJME_hourly.csv` (PJM East region, USA)
- **Size:** 145,366 hourly values from 2002 to 2018, in megawatts (MW)

More details are in `dataset/dataset_information.txt`.

## Preprocessing
1. Sorted the rows by time, because the dates jumped backward 6,041 times.
2. Averaged 4 repeated hours and filled 30 missing hours.
3. Split by time: 70% training, 15% validation, 15% test. No shuffling.
4. Scaled values to 0-1 with the minimum and maximum of the training data only.
5. Made windows of 24 hours to predict the next hour.

## Experiments
The model with the lowest validation RMSE was chosen. All four were trained for 8 rounds.

| Model | Validation RMSE (MW) |
|---|---|
| Simple guess: same as last hour | 1,380 |
| 1. LSTM 32 | 721 |
| 2. LSTM 32 + hour, day, month | 694 |
| **3. LSTM 64 + hour, day, month** | **661** |
| 4. LSTM 64 + 32 with dropout | 732 |
| **Final: model 3 trained for 40 rounds** | **288** |

![Comparison of the experiments](results/fig7_experiments.png)

## Final model
| Part | Value |
|---|---|
| Input | 24 hours x 7 values (electricity use + 6 calendar values) |
| Hidden layer | LSTM, 64 units |
| Output | Dense, 1 neuron |
| Trainable weights | 18,497 |
| Loss and optimizer | MSE, Adam (learning rate 0.001, reduced during training) |
| Batch size | 256 |

## Results on test data
| Model | MAE (MW) | MSE | RMSE (MW) | MAPE |
|---|---|---|---|---|
| Simple guess: same as last hour | 1,054.25 | 1,833,436 | 1,354.04 | 3.43% |
| First LSTM | 508.44 | 453,982 | 673.78 | 1.64% |
| **Final model** | **221.50** | **96,758** | **311.06** | **0.71%** |

![Actual and predicted use](results/fig9_actual_vs_predicted.png)

![Accuracy page of the app](screenshots/accuracy.png)

## Limitations
- The model does not know the weather or public holidays, so special days have bigger errors.
- After about 14 hours a simple guess is better, so the app stops at 12 hours.
- It learned from one US power grid and does not fit other places.

## Technologies
Python 3.14, TensorFlow / Keras, pandas, NumPy, scikit-learn, Matplotlib, Altair, Streamlit

## Run it on your computer
```bash
git clone https://github.com/Noor-hassan967/CSC342-Project-15616-ElectricityConsumptionForecasting.git
cd CSC342-Project-15616-ElectricityConsumptionForecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To train the model again, run `pip install ipykernel` and then all cells of `notebooks/model_training.ipynb`.

## Project files
```
app.py                          Streamlit app
notebooks/model_training.ipynb  Data analysis, training and evaluation
models/                         Trained model and scaler
dataset/                        Data and dataset information
results/                        Graphs and score tables
screenshots/                    Pictures of the app
```

## Acknowledgements
- Dataset: Hourly Energy Consumption by Rob Mulla (robikscube) on Kaggle, with data from PJM Interconnection
- Libraries: TensorFlow / Keras, pandas, NumPy, scikit-learn, Matplotlib, Altair and Streamlit
