import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

@st.cache_resource
def load_model_and_scaler():
    data = load_breast_cancer()
    feature_names = data.feature_names.tolist()

    # اختيار أول 10 ميزات (الـ Mean فقط)
    mean_indices = [i for i, name in enumerate(feature_names) if "mean" in name]
    X = data.data[:, mean_indices]
    y = data.target

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
    model.fit(X_train_scaled, Y_train)

    # حساب الدقة بشكل صحيح
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(Y_test, y_pred)
    
    selected_feature_names = [feature_names[i] for i in mean_indices]
    df = pd.DataFrame(data.data[:, mean_indices], columns=selected_feature_names)
    df["target"] = data.target_names[y]
    class_averages = df.groupby("target").mean().round(3)

    return model, scaler, acc, selected_feature_names, class_averages

# استلام المتغيرات بنفس الترتيب
model, scaler, accuracy, feature_names, class_averages = load_model_and_scaler()

st.set_page_config(page_title="Breast Cancer Prediction Demo", layout="wide")

st.title("🩺 Breast Cancer Tumor Prediction Demo")
st.markdown("Benign vs Malignant — using only the 10 mean features (Wisconsin dataset)")

# عرض الدقة اللي حسبناها
st.info(f"**Test set accuracy:** **{accuracy:.1%}** (Logistic Regression, 10 features)")

st.warning("""
**Important Disclaimer** This is an **educational demo only** — **NOT** a medical diagnostic tool.  
**Never** use it for real medical decisions. Always consult a qualified doctor.
""")

with st.expander("📊 Typical average values (Benign vs Malignant) — reference only"):
    st.dataframe(class_averages.style.format("{:.3f}"))

st.subheader("Enter the **mean** feature values manually:")

col1, col2 = st.columns(2)

with col1:
    mean_radius = st.number_input("Mean Radius", min_value=6.0, max_value=30.0, value=15.0, step=0.1, format="%.2f")
    mean_texture = st.number_input("Mean Texture", min_value=9.0, max_value=40.0, value=20.0, step=0.1, format="%.2f")
    mean_perimeter = st.number_input("Mean Perimeter", min_value=40.0, max_value=200.0, value=100.0, step=1.0, format="%.1f")
    mean_area = st.number_input("Mean Area", min_value=140.0, max_value=2500.0, value=700.0, step=10.0, format="%.0f")
    mean_smoothness = st.number_input("Mean Smoothness", min_value=0.05, max_value=0.16, value=0.10, step=0.001, format="%.3f")

with col2:
    mean_compactness = st.number_input("Mean Compactness", min_value=0.02, max_value=0.35, value=0.15, step=0.001, format="%.3f")
    mean_concavity = st.number_input("Mean Concavity", min_value=0.0, max_value=0.45, value=0.20, step=0.001, format="%.3f")
    mean_concave_points = st.number_input("Mean Concave Points", min_value=0.0, max_value=0.20, value=0.10, step=0.001, format="%.3f")
    mean_symmetry = st.number_input("Mean Symmetry", min_value=0.10, max_value=0.35, value=0.20, step=0.001, format="%.3f")
    mean_fractal_dimension = st.number_input("Mean Fractal Dimension", min_value=0.05, max_value=0.10, value=0.07, step=0.001, format="%.3f")

input_data = {
    feature_names[0]: mean_radius,
    feature_names[1]: mean_texture,
    feature_names[2]: mean_perimeter,
    feature_names[3]: mean_area,
    feature_names[4]: mean_smoothness,
    feature_names[5]: mean_compactness,
    feature_names[6]: mean_concavity,
    feature_names[7]: mean_concave_points,
    feature_names[8]: mean_symmetry,
    feature_names[9]: mean_fractal_dimension,
}

user_df = pd.DataFrame([input_data])
user_scaled = scaler.transform(user_df)

if st.button("Predict", type="primary"):
    prediction = model.predict(user_scaled)[0]
    probabilities = model.predict_proba(user_scaled)[0]

    prob_mal = probabilities[0] * 100 # Malignant عادة بيكون 0 في الـ dataset دي
    prob_ben = probabilities[1] * 100 # Benign عادة بيكون 1

    if prediction == 0:
        st.error("### Prediction: **Malignant** (Cancerous)")
        st.markdown(f"**Confidence:** {prob_mal:.1f}%")
        st.info(f"Benign probability: {prob_ben:.1f}%")
        st.warning("**Urgent:** Consult an oncologist immediately.")
    else:
        st.success("### Prediction: **Benign** (Non-cancerous)")
        st.markdown(f"**Confidence:** {prob_ben:.1f}%")
        st.info(f"Malignant probability: {prob_mal:.1f}%")

with st.expander("What do these features mean?"):
    st.markdown("""
    - **Radius**: mean distance from center to perimeter points  
    - **Texture**: standard deviation of gray-scale values  
    - **Perimeter** & **Area**: nucleus size  
    - **Smoothness**: local variation in radius lengths  
    - **Compactness**: perimeter² / area - 1.0  
    - **Concavity**: severity of concave portions  
    - **Concave points**: number of concave portions  
    - **Symmetry**: nuclear symmetry  
    - **Fractal dimension**: boundary complexity  
    """)

st.markdown("---")
st.caption("Educational demo only | Streamlit + scikit-learn")