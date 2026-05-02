<div align="center">
  <h1>🎓 Student Performance Prediction System (Premium Edition)</h1>
  <p><strong>A production-ready, highly visual Data Science & Machine Learning project</strong></p>

  ![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
  ![Machine Learning](https://img.shields.io/badge/Machine_Learning-XGBoost-orange.svg)
  ![Data Science](https://img.shields.io/badge/Data_Science-Pandas-150458.svg)
  ![Streamlit](https://img.shields.io/badge/Streamlit-UI%2FUX-FF4B4B.svg)
</div>

---

## 📝 GitHub Repository Description
**Copy and paste this into your GitHub Repo Description (the "About" section):**  
> *"An end-to-end Machine Learning pipeline predicting student academic outcomes. Features synthetic data simulation, an XGBoost Regressor, and a premium Glassmorphism Streamlit dashboard with interactive Plotly analytics."*

---

## 👨‍💻 About The Author
**Name:** Harshal Navale  
**Role:** Aspiring Data Scientist / Machine Learning Engineer  
**Connect with me:**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Harshal_Navale-blue.svg)](https://www.linkedin.com/in/harshal-navale-a3882a383/)  
[![GitHub](https://img.shields.io/badge/GitHub-HarshalNavale45-black.svg)](https://github.com/HarshalNavale45)  

---

## 🌟 Project Overview
This project uses an **XGBoost Regressor** trained on a synthetically generated dataset of 5,000+ student profiles. It takes inputs such as study hours, attendance, sleep, and participation, and predicts a student's final score while categorizing them into risk profiles (High Achiever, Average, At Risk).

This repository is designed to showcase an **End-to-End ML Pipeline**:
1. Complex Synthetic Data Generation (Virtual Simulation)
2. Data Preprocessing & Scaling
3. XGBoost Model Training
4. Premium Interactive Dashboard Deployment

---

## 🚀 Key Features & Upgrades
The dashboard has been upgraded to a tab-based layout for maximum readability and analytics depth:
- **Tab 1: Predictive Analytics:** Features interactive Plotly Gauge and Radar charts to compare the student against the ideal profile, plus Model Feature Importance (horizontal bar chart).
- **Tab 2: Dataset Explorer (EDA):** An exploratory data analysis section featuring raw dataset viewing, a dynamic **Correlation Heatmap**, and Risk-colored Scatter Plots.
- **Tab 3: Automated Study Plan:** Generates actionable, AI-driven recommendations based on the predicted weaknesses (e.g., sleep deprivation warnings, attendance goals).
- **Glassmorphism Design:** Modern, blurred-background UI cards overlaid on a smooth animated gradient.

---

## 📂 Folder Structure
```text
Student-Performance-Prediction/
│
├── data/                  # Generated CSV datasets
├── models/                # Saved XGBoost (.pkl) and Scaler (.pkl)
├── notebooks/             # (Optional) EDA and Experiments
├── src/                   # Core Python scripts
│   ├── data_generator.py  # Generates synthetic correlated data
│   └── model_training.py  # Trains and exports the ML model
├── main.py                # Premium Streamlit Dashboard application
├── requirements.txt       # Dependencies
└── README.md              # Project Documentation
```

---

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost
- **Frontend / UI:** Streamlit (with Custom CSS animations)
- **Visualizations:** Plotly Graphic Objects & Plotly Express

---

## 💻 Installation & Setup

**1. Clone the Repository:**
```bash
git clone https://github.com/HarshalNavale45/Machine-Learning--Student-Performance-Prediction-System.git
cd Machine-Learning--Student-Performance-Prediction-System
```

**2. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**3. Generate Data & Train Model (One-time Setup):**
```bash
# Generates 5000 student records into the data/ folder
python src/data_generator.py

# Trains the XGBoost model and saves the .pkl files
python src/model_training.py
```

**4. Run the Dashboard:**
```bash
streamlit run main.py
```

---

## 📊 Virtual Simulation (Data Logic)
Since real student data is highly protected, this project uses a Virtual Simulation algorithm (`src/data_generator.py`). 
Instead of purely random noise, the script injects **statistical correlations**. For example:
- High Study Hours linearly correlates with higher grades.
- Extracurricular participation acts as a multiplier.
- Sleep deprivation negatively weights the final outcome.

This ensures the ML model detects actual patterns during training and acts as a strong proxy for real-world modeling.

---

## 🤝 Contributing
Contributions are always welcome. Please open an issue first to discuss what you would like to change.

<div align="center">
  <i>Built for Data Science and Machine Learning Portfolio Preparation.</i>
</div>
