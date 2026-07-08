
import streamlit as st
import pandas as pd
import joblib
import numpy as np
# LabelEncoder is still needed if you want to inspect classes, but its instances are loaded
from sklearn.preprocessing import LabelEncoder

# Load the trained model and scaler
best_model = joblib.load('best_teen_depression_model.pkl')
scaler = joblib.load('scaler.pkl')
# Load the fitted label encoders
fitted_label_encoders = joblib.load('label_encoders.pkl')

# Define feature names as used in training
feature_names = [
    'age', 'gender', 'daily_social_media_hours', 'platform_usage',
    'sleep_hours', 'screen_time_before_sleep', 'academic_performance',
    'physical_activity', 'social_interaction_level', 'stress_level',
    'anxiety_level', 'addiction_level'
]

# Removed hardcoded LabelEncoder initializations and fits
# le_gender = LabelEncoder()
# le_gender.fit(['female', 'male'])
# le_platform_usage = LabelEncoder()
# le_platform_usage.fit(['Both', 'Instagram', 'TikTok'])
# le_social_interaction = LabelEncoder()
# le_social_interaction.fit(['high', 'low', 'medium'])

st.set_page_config(page_title="Teen Depression Prediction App", layout="centered")

st.title("Teen Depression Prediction System")
st.markdown("### A Screening Tool for Early Identification")
st.markdown("Enter the teenager's details to predict their likelihood of depression.")

# IMPORTANT DISCLAIMER for 100% Accuracy
st.warning(
    "**Important Note on Model Accuracy:** The selected model (Decision Tree) achieved 100% accuracy "
    "in testing on the given dataset. While this seems perfect, it can sometimes indicate **overfitting** "
    "or limitations of the dataset, meaning it might not generalize perfectly to new, unseen data. "
    "This application is intended as a **screening tool** and not a diagnostic one. "
    "Always consult with a mental health professional for proper diagnosis and guidance."
)


# Input fields for features
input_features = {}

st.header("Teenager Details")

# Numeric inputs
input_features['age'] = st.slider('Age', min_value=13, max_value=19, value=15)
input_features['daily_social_media_hours'] = st.number_input('Daily Social Media Hours', min_value=1.0, max_value=8.0, value=4.5, step=0.1)
input_features['sleep_hours'] = st.number_input('Sleep Hours', min_value=4.0, max_value=9.0, value=7.0, step=0.1)
input_features['screen_time_before_sleep'] = st.number_input('Screen Time Before Sleep', min_value=0.0, max_value=3.0, value=1.5, step=0.1)
input_features['academic_performance'] = st.number_input('Academic Performance (1-4 GPA)', min_value=1.0, max_value=4.0, value=2.9, step=0.1)
input_features['physical_activity'] = st.number_input('Physical Activity (hours/day)', min_value=0.0, max_value=2.0, value=1.0, step=0.1)
input_features['stress_level'] = st.slider('Stress Level (1-10)', min_value=1, max_value=10, value=5)
input_features['anxiety_level'] = st.slider('Anxiety Level (1-10)', min_value=1, max_value=10, value=5)
input_features['addiction_level'] = st.slider('Addiction Level (1-10)', min_value=1, max_value=10, value=5)

# Categorical inputs
# Use the loaded fitted encoders' classes for selectbox options
input_features['gender'] = st.selectbox('Gender', options=fitted_label_encoders['gender'].classes_)
input_features['platform_usage'] = st.selectbox('Platform Usage', options=fitted_label_encoders['platform_usage'].classes_)
input_features['social_interaction_level'] = st.selectbox('Social Interaction Level', options=fitted_label_encoders['social_interaction_level'].classes_)


if st.button('Predict Depression'):
    with st.spinner('Making prediction...'):
        # Create a DataFrame from input features
        input_df = pd.DataFrame([input_features])

        # Encode categorical features using the loaded fitted encoders
        input_df['gender'] = fitted_label_encoders['gender'].transform(input_df['gender'])
        input_df['platform_usage'] = fitted_label_encoders['platform_usage'].transform(input_df['platform_usage'])
        input_df['social_interaction_level'] = fitted_label_encoders['social_interaction_level'].transform(input_df['social_interaction_level'])

        # Ensure the order of columns matches the training data
        input_df = input_df[feature_names]

        # Scale the numerical features
        # Note: The scaler was fitted on the entire X (which included encoded categoricals)
        # So, we apply scaler on the whole input_df after encoding.
        input_scaled = scaler.transform(input_df)

        # Make prediction
        prediction = best_model.predict(input_scaled)

        # Get prediction probability if the model supports it
        prediction_proba = None
        if hasattr(best_model, 'predict_proba'):
            prediction_proba = best_model.predict_proba(input_scaled)[:, 1]

        st.subheader("Prediction Result")
        
        if prediction[0] == 1:
            st.error("Prediction: **LIKELY TO BE DEPRESSED**")
            if prediction_proba is not None:
                st.info(f"Confidence of Depression: **{prediction_proba[0]:.2%}**")
            st.markdown(
                """
                <div style="background-color:#ffebeb; padding:10px; border-radius:5px; border:1px solid #ffcccc;">
                    <p style="font-size:16px;">
                        This model identifies characteristics in the input that align with individuals previously classified as **Depressed** in its training data.
                    </p>
                    <p style="font-size:18px; font-weight:bold; color:red;">
                        🚨 **Urgent Recommendation:** It is highly advisable to seek professional medical or psychological advice immediately for a proper diagnosis and guidance.
                    </p>
                    <p style="font-size:14px; font-style:italic;">
                        Remember, this tool is for screening purposes only and is not a substitute for a professional clinical evaluation.
                    </p>
                </div>
                """, unsafe_allow_html=True
            )
        else:
            st.success("Prediction: **NOT LIKELY TO BE DEPRESSED**")
            if prediction_proba is not None:
                st.info(f"Confidence of Not Depressed: **{(1 - prediction_proba[0]):.2%}**")
            st.markdown(
                """
                <div style="background-color:#e6ffe6; padding:10px; border-radius:5px; border:1px solid #ccffcc;">
                    <p style="font-size:16px;">
                        The input characteristics do not strongly align with patterns identified for depression in the model's training data.
                    </p>
                    <p style="font-size:16px;">
                        While this suggests a low likelihood of depression according to the model, continuous monitoring of well-being is always recommended. If any concerns arise, please do not hesitate to seek professional medical or psychological advice.
                    </p>
                    <p style="font-size:14px; font-style:italic;">
                        This tool is for screening purposes only. A professional evaluation is essential for any mental health concerns.
                    </p>
                </div>
                """, unsafe_allow_html=True
            )

st.markdown("--- ")
st.markdown("**Disclaimer:** This application provides a predictive analysis based on the input data and a trained machine learning model. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for any health concerns.")
