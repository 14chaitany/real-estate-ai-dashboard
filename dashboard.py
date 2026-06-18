import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# --- PAGE SETUP ---
st.set_page_config(page_title="Real Estate AI Dashboard", layout="wide")
st.title("🏡 Real Estate Analytics & AI Predictor")
st.markdown("Developed as part of my Data Analytics & Machine Learning Internship.")

# --- 1. LOAD LOCAL KAGGLE DATA (Task 1 & 2 Requirement) ---
@st.cache_data
def load_data():
    # Loading the local Kaggle CSV file directly from your folder
    data = pd.read_csv("Housing.csv")
    return data

df = load_data()

# --- 2. DATA PREPROCESSING (Task 2 Requirement) ---
binary_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_columns:
    df[col] = df[col].map({'yes': 1, 'no': 0}) 

df['furnishingstatus'] = df['furnishingstatus'].map({'unfurnished': 0, 'semi-furnished': 1, 'furnished': 2})

# --- DASHBOARD TABS ---
tab1, tab2 = st.tabs(["📊 Data Analytics (Task 1)", "🤖 Machine Learning (Task 2)"])

with tab1:
    st.header("Exploratory Data Analysis")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Houses Analyzed", len(df))
    # UPDATED: Changed to ₹ for Rupees
    col2.metric("Average House Price", f"₹{df['price'].mean():,.0f}")
    col3.metric("Average Square Footage", f"{df['area'].mean():,.0f} sqft")

    st.subheader("1. Raw Dataset")
    st.dataframe(df.head(10))

    st.subheader("2. Visualizations")
    
    # Scatter Plot
    st.write("**Scatter Plot:** How does size affect the price?")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x='area', y='price', hue='airconditioning', palette='coolwarm', ax=ax1)
    ax1.set_title("House Price vs. Area (Color = Air Conditioning)")
    # UPDATED: Force the graph Y-axis to show Rupees
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"₹{int(x):,}"))
    st.pyplot(fig1)

    # Bar Chart
    st.write("**Bar Chart:** Average price based on number of bedrooms.")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    avg_price_bed = df.groupby('bedrooms')['price'].mean().reset_index()
    sns.barplot(data=avg_price_bed, x='bedrooms', y='price', palette='viridis', ax=ax2)
    ax2.set_title("Average Price per Bedroom Count")
    # UPDATED: Force the graph Y-axis to show Rupees
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"₹{int(x):,}"))
    st.pyplot(fig2)

    # Correlation Heatmap
    st.write("**Heatmap:** Which features have the strongest correlation with Price?")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='RdBu', fmt=".2f", ax=ax3)
    st.pyplot(fig3)

with tab2:
    st.header("AI House Price Predictor")
    st.write("Train a Linear Regression model in real-time and predict a custom house price.")

    # --- 3. TRAIN THE MODEL (Task 2 Requirement) ---
    features = ['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus']
    X = df[features]
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    accuracy = r2_score(y_test, predictions)
    
    st.success(f"✅ Model trained successfully! Mathematical Accuracy (R-squared) on unseen test data: **{accuracy*100:.1f}%**")

    # --- 4. INTERACTIVE PREDICTIONS ---
    st.subheader("Predict a Custom House Price")
    
    col_a, col_b = st.columns(2)
    with col_a:
        in_area = st.slider("Square Footage (Area)", 1000, 10000, 4000)
        in_bed = st.slider("Bedrooms", 1, 6, 3)
        in_bath = st.slider("Bathrooms", 1, 4, 2)
        in_stories = st.slider("Stories", 1, 4, 2)
    with col_b:
        in_ac = st.selectbox("Has Air Conditioning?", ["Yes", "No"])
        in_mainroad = st.selectbox("Connected to Main Road?", ["Yes", "No"])
        in_parking = st.slider("Parking Spaces", 0, 3, 1)
        in_furn = st.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished"])

    input_data = pd.DataFrame({
        'area': [in_area], 'bedrooms': [in_bed], 'bathrooms': [in_bath], 'stories': [in_stories],
        'mainroad': [1 if in_mainroad == "Yes" else 0], 'guestroom': [0], 'basement': [0],
        'hotwaterheating': [0], 'airconditioning': [1 if in_ac == "Yes" else 0],
        'parking': [in_parking], 'prefarea': [0],
        'furnishingstatus': [0 if in_furn == "Unfurnished" else 1 if in_furn == "Semi-Furnished" else 2]
    })

    if st.button("🤖 Predict Market Value", type="primary"):
        my_prediction = model.predict(input_data)[0]
        # UPDATED: Changed to ₹ for Rupees
        st.metric(label="Estimated House Price", value=f"₹{my_prediction:,.2f}")
        st.balloons()