# ===============================
# IMPORTS (MUST BE FIRST)
# ===============================
import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="AI Health Cost Advisor", layout="wide")

st.title("🏥 AI Personal Health Financial Advisor")
st.markdown("Predict healthcare cost, understand risk, and receive lifestyle guidance.")

# ===============================
# LOAD DATA
# ===============================
data = pd.read_csv("clean_healthcare_dataset.csv")

# ===============================
# ENCODERS
# ===============================
le_gender = LabelEncoder()
le_smoker = LabelEncoder()
le_activity = LabelEncoder()
le_diet = LabelEncoder()
le_insurance = LabelEncoder()

le_diabetes = LabelEncoder()
le_hypertension = LabelEncoder()
le_heart = LabelEncoder()
le_asthma = LabelEncoder()

# ===============================
# ENCODE DATA
# ===============================
data['gender'] = le_gender.fit_transform(data['gender'])
data['smoker'] = le_smoker.fit_transform(data['smoker'])
data['physical_activity'] = le_activity.fit_transform(data['physical_activity'])
data['diet_quality'] = le_diet.fit_transform(data['diet_quality'])
data['insurance_type'] = le_insurance.fit_transform(data['insurance_type'])

data['diabetes'] = le_diabetes.fit_transform(data['diabetes'])
data['hypertension'] = le_hypertension.fit_transform(data['hypertension'])
data['heart_disease'] = le_heart.fit_transform(data['heart_disease'])
data['asthma'] = le_asthma.fit_transform(data['asthma'])

# ===============================
# TRAIN MODEL
# ===============================
X = data.drop("annual_medical_cost", axis=1)
y = data["annual_medical_cost"]

model = RandomForestRegressor()
model.fit(X, y)

# ===============================
# INPUT UI
# ===============================
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 80, 30)
    gender = st.selectbox("Gender", le_gender.classes_)
    height = st.number_input("Height (cm)", 140, 210, 170)
    weight = st.number_input("Weight (kg)", 40, 150, 65)

with col2:
    smoker = st.selectbox("Smoker", le_smoker.classes_)
    diabetes = st.selectbox("Diabetes", le_diabetes.classes_)
    hypertension = st.selectbox("Hypertension", le_hypertension.classes_)
    heart = st.selectbox("Heart Disease", le_heart.classes_)
    asthma = st.selectbox("Asthma", le_asthma.classes_)

with col3:
    activity = st.selectbox("Activity Level", le_activity.classes_)
    sleep = st.slider("Sleep Hours", 3, 10, 7)
    stress = st.slider("Stress Level", 1, 10, 5)
    diet = st.selectbox("Diet Quality", le_diet.classes_)

# ===============================
# HEALTHCARE USAGE
# ===============================
st.subheader("Healthcare Usage")
c1, c2, c3 = st.columns(3)

with c1:
    doctor = st.number_input("Doctor visits/year", 0, 10, 1)
with c2:
    hospital = st.number_input("Hospital admissions/year", 0, 5, 0)
with c3:
    med = st.number_input("Medication count", 0, 8, 1)

# ===============================
# FINANCIAL
# ===============================
st.subheader("Financial Details")
f1, f2, f3 = st.columns(3)

with f1:
    insurance = st.selectbox("Insurance Type", le_insurance.classes_)
with f2:
    coverage = st.slider("Coverage %", 0, 100, 50)
with f3:
    previous = st.number_input("Previous Year Cost", 0, 100000, 20000)

# ===============================
# BMI
# ===============================
bmi = weight / ((height/100)**2)
st.info(f"Calculated BMI: {round(bmi,2)}")

# ===============================
# PREDICTION
# ===============================
if st.button("🔮 Predict Healthcare Cost", use_container_width=True):

    input_df = pd.DataFrame({
        'age':[age],
        'gender':[le_gender.transform([gender])[0]],
        'height_cm':[height],
        'weight_kg':[weight],
        'bmi':[bmi],
        'smoker':[le_smoker.transform([smoker])[0]],
        'diabetes':[le_diabetes.transform([diabetes])[0]],
        'hypertension':[le_hypertension.transform([hypertension])[0]],
        'heart_disease':[le_heart.transform([heart])[0]],
        'asthma':[le_asthma.transform([asthma])[0]],
        'physical_activity':[le_activity.transform([activity])[0]],
        'sleep_hours':[sleep],
        'stress_level':[stress],
        'diet_quality':[le_diet.transform([diet])[0]],
        'doctor_visits':[doctor],
        'hospital_admissions':[hospital],
        'medication_count':[med],
        'insurance_type':[le_insurance.transform([insurance])[0]],
        'coverage_pct':[coverage],
        'previous_cost':[previous]
    })

    pred = model.predict(input_df)[0]

    st.success(f"💰 Predicted Annual Cost: ₹ {round(pred,2)}")

    # ===============================
    # RISK
    # ===============================
    risk_score = 0
    if bmi > 30: risk_score += 2
    if smoker == "Yes": risk_score += 2
    if diabetes == "Yes": risk_score += 1
    if hypertension == "Yes": risk_score += 1
    if heart == "Yes": risk_score += 2

    risk = "Low" if risk_score <= 2 else "Medium" if risk_score <= 5 else "High"
    st.warning(f"⚠ Health Risk Level: {risk}")

    # ===============================
    # RECOMMENDATIONS
    # ===============================
    st.subheader("📌 Recommendations")
    if bmi > 25: st.write("• Maintain healthy weight")
    if smoker == "Yes": st.write("• Quit smoking")
    if sleep < 7: st.write("• Improve sleep")
    if stress > 6: st.write("• Manage stress")
    if diet == "Poor": st.write("• Improve diet quality")

    # ===============================
    # INSURANCE
    # ===============================
    st.subheader("🛡 Insurance Advice")
    if pred < 30000:
        st.write("Basic plan sufficient")
    elif pred < 70000:
        st.write("Government plan recommended")
    else:
        st.write("Premium private insurance advised")

# ===============================
# INSIGHTS
# ===============================
st.divider()
st.header("🔎 Advanced Insights")

st.subheader("Cost Distribution")
st.bar_chart(data['annual_medical_cost'].value_counts().head(20))

st.subheader("Disease Impact")
d1,d2,d3,d4 = st.columns(4)

with d1:
    st.write("Diabetes")
    st.bar_chart(data.groupby("diabetes")["annual_medical_cost"].mean())
with d2:
    st.write("Hypertension")
    st.bar_chart(data.groupby("hypertension")["annual_medical_cost"].mean())
with d3:
    st.write("Heart")
    st.bar_chart(data.groupby("heart_disease")["annual_medical_cost"].mean())
with d4:
    st.write("Asthma")
    st.bar_chart(data.groupby("asthma")["annual_medical_cost"].mean())

st.subheader("Lifestyle Impact")
l1,l2 = st.columns(2)

with l1:
    st.bar_chart(data.groupby("physical_activity")["annual_medical_cost"].mean())
with l2:
    st.bar_chart(data.groupby("diet_quality")["annual_medical_cost"].mean())