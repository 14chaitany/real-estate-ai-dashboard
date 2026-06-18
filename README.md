🏡 Real Estate AI Analytics Dashboard

A full-stack Data Science and Machine Learning web application built with Python and Streamlit. This project performs exploratory data analysis (EDA) on real-world Kaggle housing data and deploys a live Linear Regression model to predict property values in Indian Rupees (₹).

🌟 Key Features

Exploratory Data Analysis: Real-time calculation of dataset metrics using Pandas.

Interactive Visualizations: Integrated Matplotlib and Seaborn to render dynamic Scatter Plots, Bar Charts, and Correlation Heatmaps.

Machine Learning Predictor: Trains a Scikit-Learn LinearRegression model on the fly using 12 distinct housing features.

User Interface: Built a responsive, interactive UI using Streamlit, allowing users to adjust parameters (sqft, bedrooms, AC) and receive instant AI price predictions.

🛠️ Technologies Used

Language: Python

Web Framework: Streamlit

Data Manipulation: Pandas

Machine Learning: Scikit-Learn

Data Visualization: Matplotlib, Seaborn

🚀 How to Run Locally

Clone this repository.

Install the required dependencies: pip install -r requirements.txt

Run the dashboard: streamlit run dashboard.py