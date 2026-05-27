import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------------
# Load Dataset
# -----------------------------------
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

# -----------------------------------
# Train-Test Split
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Random Forest Classifier
# -----------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=True,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------------
# Predictions
# -----------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# -----------------------------------
# Streamlit UI
# -----------------------------------
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="centered"
)

st.title("Breast Cancer Prediction")
st.write("Random Forest Classifier Project")

# -----------------------------------
# Accuracy
# -----------------------------------
st.subheader("Model Accuracy")

st.success(f"{accuracy * 100:.2f}%")

# -----------------------------------
# User Inputs
# -----------------------------------
st.subheader("Enter Tumor Details")

mean_radius = st.number_input(
    "Mean Radius",
    min_value=0.0,
    value=14.0
)

mean_texture = st.number_input(
    "Mean Texture",
    min_value=0.0,
    value=20.0
)

mean_perimeter = st.number_input(
    "Mean Perimeter",
    min_value=0.0,
    value=90.0
)

mean_area = st.number_input(
    "Mean Area",
    min_value=0.0,
    value=600.0
)

mean_smoothness = st.number_input(
    "Mean Smoothness",
    min_value=0.0,
    value=0.1,
    format="%.4f"
)

# -----------------------------------
# Prediction
# -----------------------------------
if st.button("Predict"):

    # Create full feature vector
    input_data = [0] * 30

    input_data[0] = mean_radius
    input_data[1] = mean_texture
    input_data[2] = mean_perimeter
    input_data[3] = mean_area
    input_data[4] = mean_smoothness

    prediction = model.predict([input_data])[0]

    result = (
        "Malignant (Cancerous)"
        if prediction == 0
        else "Benign (Non-Cancerous)"
    )

    st.subheader("Prediction Result")

    if prediction == 0:
        st.error(result)
    else:
        st.success(result)

# -----------------------------------
# Show Dataset
# -----------------------------------
if st.checkbox("Show Dataset"):

    df = X.copy()
    df["target"] = y

    st.write(df.head())

# -----------------------------------
# Classification Report
# -----------------------------------
if st.checkbox("Show Classification Report"):

    report = classification_report(y_test, y_pred)

    st.text(report)