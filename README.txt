# 🦠 Epidemic Spread Prediction using Machine Learning

## 📌 Overview
This project predicts the future spread of an epidemic using historical time-series data.  
It forecasts the **next 7 days of daily cases** for a selected country using a machine learning model.

The model leverages multiple real-world factors such as **cases, vaccination, ICU usage, and mobility trends** to learn how diseases spread over time.

---

## 🎯 Objective
- Predict future daily cases using historical epidemic data  
- Understand patterns influencing disease spread  
- Build a practical ML-based forecasting system  

---

## 📊 Dataset Description
The dataset consists of time-series epidemic data for multiple countries.

### 🔹 Features Used
- Confirmed Cases  
- Deaths  
- Recovered Cases  
- Active Cases  
- Daily Cases (target variable)  
- People Vaccinated  
- People Fully Vaccinated  
- Daily Vaccinations  
- ICU Occupancy  
- Mobility Data:
  - Retail & Recreation  
  - Workplaces  
  - Residential  

---

## ⚙️ Model Used

### 🚀 XGBoost Regressor
XGBoost is used because:
- Excellent performance on structured data  
- Captures non-linear relationships  
- Handles missing and noisy data effectively  
- Fast and efficient  

---

## 🧠 Methodology

### Step-by-step approach:

1. **Data Cleaning**
   - Handle missing values
   - Remove irrelevant rows (e.g., excessive zeros)

2. **Sorting**
   - Data sorted by country and date

3. **Feature Engineering**
   - Use previous days (lag features)
   - Combine epidemic + mobility + vaccination data

4. **Training**
   - Train XGBoost model on historical data

5. **Validation**
   - Use normal train-test split
   - Evaluate using MAE

6. **Prediction**
   - Predict next 7 days recursively

---

## 📈 Output

The model provides:

- 📅 Next 7 days predicted daily cases  
- 📊 Graph: Actual vs Predicted values  
- 📉 Error metric (MAE)  

---

## 🖥️ Project Structure
epidemic_project_4files/
│
├── main.py # Entry point (input + output)
├── model_pipeline.py # Model training & prediction logic
├── utils.py # Helper functions
├── config.py # Configuration settings
├── app.py # Streamlit app
├── README.md # Documentation
└── data/
└── cleaned_data.csv # Dataset


---

## 🚀 How to Run

### 1️⃣ Clone Repository
```bash
git clone https://github.com/your-username/epidemic-spread-prediction.git
cd epidemic-spread-prediction

# install libraries 
pip install -r requirements.txt

#Run Main Program
python main.py

🌐 Run Streamlit App
streamlit run app.py
