import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #45a049;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load and train the model
@st.cache_resource
def load_and_train_model():
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='species')
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Test accuracy
    accuracy = model.score(X_test_scaled, y_test)
    
    return model, scaler, iris, accuracy

# Load model and data
model, scaler, iris, accuracy = load_and_train_model()

# Species mapping
species_map = {0: 'Setosa', 1: 'Versicolour', 2: 'Virginica'}
color_map = {'Setosa': '#FF6B6B', 'Versicolour': '#4ECDC4', 'Virginica': '#45B7D1'}

# Title
st.title("🌸 Iris Flower Classification")
st.markdown("### Predict the species of Iris flower based on its measurements")

# Display model accuracy
st.sidebar.success(f"📊 Model Accuracy: {accuracy*100:.2f}%")

# Sidebar for input
st.sidebar.header("📝 Input Parameters")

def user_input_features():
    # Create sliders for input
    sepal_length = st.sidebar.slider(
        "Sepal Length (cm)",
        min_value=4.0,
        max_value=8.0,
        value=5.8,
        step=0.1,
        help="Length of the sepal in centimeters"
    )
    
    sepal_width = st.sidebar.slider(
        "Sepal Width (cm)",
        min_value=2.0,
        max_value=4.5,
        value=3.0,
        step=0.1,
        help="Width of the sepal in centimeters"
    )
    
    petal_length = st.sidebar.slider(
        "Petal Length (cm)",
        min_value=1.0,
        max_value=7.0,
        value=4.0,
        step=0.1,
        help="Length of the petal in centimeters"
    )
    
    petal_width = st.sidebar.slider(
        "Petal Width (cm)",
        min_value=0.1,
        max_value=2.5,
        value=1.3,
        step=0.1,
        help="Width of the petal in centimeters"
    )
    
    data = {
        'sepal length (cm)': sepal_length,
        'sepal width (cm)': sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)': petal_width
    }
    
    features = pd.DataFrame(data, index=[0])
    return features

# Get input from user
input_df = user_input_features()

# Display input values
st.subheader("📊 Current Input Values")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Sepal Length", f"{input_df['sepal length (cm)'][0]:.1f} cm")
with col2:
    st.metric("Sepal Width", f"{input_df['sepal width (cm)'][0]:.1f} cm")
with col3:
    st.metric("Petal Length", f"{input_df['petal length (cm)'][0]:.1f} cm")
with col4:
    st.metric("Petal Width", f"{input_df['petal width (cm)'][0]:.1f} cm")

# Make prediction
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)[0]
prediction_proba = model.predict_proba(input_scaled)[0]
predicted_species = species_map[prediction]
confidence = max(prediction_proba) * 100

# Display prediction
st.markdown("---")
st.subheader("🎯 Prediction Result")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    # Styled prediction box
    st.markdown(f"""
        <div class="prediction-box" style="background-color: {color_map[predicted_species]}20; border: 2px solid {color_map[predicted_species]};">
            <h2 style="color: {color_map[predicted_species]}; margin-bottom: 10px;">{predicted_species}</h2>
            <p style="font-size: 18px; margin: 0;">Confidence: {confidence:.2f}%</p>
        </div>
    """, unsafe_allow_html=True)

# Display confidence for all species
st.subheader("📈 Prediction Confidence")
confidence_df = pd.DataFrame({
    'Species': list(species_map.values()),
    'Confidence (%)': prediction_proba * 100
})

# Create bar chart for confidence
fig = px.bar(confidence_df, x='Species', y='Confidence (%)', 
             color='Species', color_discrete_map=color_map,
             title="Prediction Confidence for Each Species")
fig.update_layout(showlegend=False, height=400)
st.plotly_chart(fig, use_container_width=True)

# Visualization Section
st.markdown("---")
st.subheader("📊 Data Visualization")

# Create tabs for different visualizations
tab1, tab2, tab3 = st.tabs(["Feature Distribution", "Pair Plot", "Feature Importance"])

with tab1:
    # Load full dataset for visualization
    iris_full = load_iris()
    df_full = pd.DataFrame(iris_full.data, columns=iris_full.feature_names)
    df_full['species'] = [species_map[i] for i in iris_full.target]
    
    # Feature selection for distribution
    feature_to_plot = st.selectbox(
        "Select feature to visualize:",
        iris_full.feature_names
    )
    
    fig = px.histogram(df_full, x=feature_to_plot, color='species',
                       color_discrete_map=color_map,
                       title=f"Distribution of {feature_to_plot} by Species",
                       barmode='overlay')
    fig.update_layout(bargap=0.1)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    # Pair plot using seaborn and matplotlib
    fig = plt.figure(figsize=(10, 8))
    sns.pairplot(df_full, hue='species', palette=color_map, diag_kind='hist')
    st.pyplot(fig)

with tab3:
    # Feature importance from Random Forest
    feature_importance = pd.DataFrame({
        'Feature': iris.feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    fig = px.bar(feature_importance, x='Importance', y='Feature',
                 orientation='h', title="Feature Importance",
                 color='Importance', color_continuous_scale='Viridis')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Information about the project
st.markdown("---")
with st.expander("ℹ️ About this Project"):
    st.markdown("""
    ### Iris Flower Classification Project
    
    **Objective:** Classify iris flowers into three species (Setosa, Versicolour, Virginica) based on sepal and petal measurements.
    
    **Features Used:**
    - Sepal Length
    - Sepal Width  
    - Petal Length
    - Petal Width
    
    **Machine Learning Model:** Random Forest Classifier
    
    **Dataset:** Fisher's Iris dataset (150 samples, 50 per species)
    
    **How to Use:**
    1. Adjust the input parameters in the sidebar
    2. The model will automatically predict the species
    3. View confidence scores and visualizations
    
    **Model Performance:** Achieved {:.1f}% accuracy on test data
    """.format(accuracy*100))