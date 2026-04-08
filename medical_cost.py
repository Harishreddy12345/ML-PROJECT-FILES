import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# ---------------- DATA LOAD ----------------
data = pd.read_csv("upgraded_medical_cost_dataset.csv")

# ---------------- ENCODERS ----------------
le_gender = LabelEncoder()
le_smoker = LabelEncoder()
le_activity = LabelEncoder()
le_insurance = LabelEncoder()
le_city = LabelEncoder()

# NEW encoders
le_income = LabelEncoder()
le_occupation = LabelEncoder()
le_diet = LabelEncoder()
le_alcohol = LabelEncoder()
le_exercise = LabelEncoder()
le_pollution = LabelEncoder()

# ---------------- ENCODE DATA ----------------
data['gender'] = le_gender.fit_transform(data['gender'])
data['smoker'] = le_smoker.fit_transform(data['smoker'])
data['physical_activity_level'] = le_activity.fit_transform(data['physical_activity_level'])
data['insurance_type'] = le_insurance.fit_transform(data['insurance_type'])
data['city_type'] = le_city.fit_transform(data['city_type'])

# New columns
data['income_level'] = le_income.fit_transform(data['income_level'])
data['occupation_type'] = le_occupation.fit_transform(data['occupation_type'])
data['diet_quality'] = le_diet.fit_transform(data['diet_quality'])
data['alcohol_consumption'] = le_alcohol.fit_transform(data['alcohol_consumption'])
data['exercise_frequency'] = le_exercise.fit_transform(data['exercise_frequency'])
data['pollution_level'] = le_pollution.fit_transform(data['pollution_level'])

# ---------------- SPLIT ----------------
X = data.drop('annual_medical_cost', axis=1)
y = data['annual_medical_cost']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL COMPARISON ----------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor()
}

best_model = None
best_score = -999

print("\nModel Performance:")
for name, m in models.items():
    m.fit(X_train, y_train)
    preds = m.predict(X_test)
    score = r2_score(y_test, preds)
    print(name)
    print("R2:", score)
    print("MAE:", mean_absolute_error(y_test, preds))
    print("----------------")
    if score > best_score:
        best_score = score
        best_model = m

model = best_model
print("Best Model Selected:", model)

joblib.dump(model, "medical_model.pkl")

# ---------------- FEATURE IMPORTANCE ----------------
if hasattr(model, "feature_importances_"):
    plt.figure(figsize=(10,6))
    plt.barh(X.columns, model.feature_importances_)
    plt.title("Feature Importance")
    plt.show()

# ---------------- USER INPUT ----------------
print("\nEnter Patient Details")

age = int(input("Age: "))
gender = input("Gender (Male/Female): ").capitalize()
bmi = float(input("BMI: "))
smoker = input("Smoker (Yes/No): ").capitalize()
diabetes = int(input("Diabetes (1/0): "))
hypertension = int(input("Hypertension (1/0): "))
heart_disease = int(input("Heart Disease (1/0): "))
asthma = int(input("Asthma (1/0): "))
activity = input("Activity (Low/Medium/High): ").capitalize()
daily_steps = int(input("Daily Steps: "))
sleep_hours = float(input("Sleep Hours: "))
stress_level = int(input("Stress Level (1-10): "))
doctor_visits = int(input("Doctor Visits/year: "))
hospital_admissions = int(input("Hospital Admissions/year: "))
medication_count = int(input("Medication Count: "))
insurance_type = input("Insurance (Private/Government): ").capitalize()
coverage = int(input("Coverage %: "))
city = input("City (Urban/Rural): ").capitalize()
previous_cost = float(input("Previous Cost: "))

# New features input
income = input("Income (Low/Medium/High): ").capitalize()
occupation = input("Occupation (Student/IT/Labor/Business/Retired): ").capitalize()
diet = input("Diet (Poor/Average/Good): ").capitalize()
alcohol = input("Alcohol (Yes/No): ").capitalize()
exercise = input("Exercise (Rare/Weekly/Daily): ").capitalize()
screen = int(input("Screen Time Hours: "))
distance = int(input("Distance to hospital km: "))
checkups = int(input("Preventive checkups/year: "))
pollution = input("Pollution (Low/Medium/High): ").capitalize()

# ---------------- INPUT DATAFRAME ----------------
input_data = pd.DataFrame({
    'age':[age],
    'gender':[le_gender.transform([gender])[0]],
    'bmi':[bmi],
    'smoker':[le_smoker.transform([smoker])[0]],
    'diabetes':[diabetes],
    'hypertension':[hypertension],
    'heart_disease':[heart_disease],
    'asthma':[asthma],
    'physical_activity_level':[le_activity.transform([activity])[0]],
    'daily_steps':[daily_steps],
    'sleep_hours':[sleep_hours],
    'stress_level':[stress_level],
    'doctor_visits_per_year':[doctor_visits],
    'hospital_admissions':[hospital_admissions],
    'medication_count':[medication_count],
    'insurance_type':[le_insurance.transform([insurance_type])[0]],
    'insurance_coverage_pct':[coverage],
    'city_type':[le_city.transform([city])[0]],
    'previous_year_cost':[previous_cost],
    'income_level':[le_income.transform([income])[0]],
    'occupation_type':[le_occupation.transform([occupation])[0]],
    'diet_quality':[le_diet.transform([diet])[0]],
    'alcohol_consumption':[le_alcohol.transform([alcohol])[0]],
    'exercise_frequency':[le_exercise.transform([exercise])[0]],
    'screen_time_hours':[screen],
    'distance_to_hospital_km':[distance],
    'preventive_checkups':[checkups],
    'pollution_level':[le_pollution.transform([pollution])[0]]
})

# ---------------- PREDICTION ----------------
prediction = model.predict(input_data)[0]
print("\nPredicted Annual Medical Cost: ₹", round(prediction,2))

# ---------------- RISK SCORE ----------------
risk_score = 0
if bmi>30: risk_score+=2
if smoker=="Yes": risk_score+=2
if diabetes==1: risk_score+=1
if hypertension==1: risk_score+=1
if heart_disease==1: risk_score+=2

risk = "Low" if risk_score<=2 else "Medium" if risk_score<=5 else "High"
print("Health Risk:",risk)

# ---------------- RECOMMENDATIONS ----------------
print("\nRecommendations:")
if bmi>25: print("- Maintain healthy weight")
if smoker=="Yes": print("- Quit smoking")
if sleep_hours<7: print("- Improve sleep")
if stress_level>6: print("- Reduce stress")
if daily_steps<5000: print("- Increase activity")
if diet=="Poor": print("- Improve diet quality")

# ---------------- INSURANCE ----------------
if prediction<30000:
    print("Insurance Suggestion: Basic Plan")
elif prediction<70000:
    print("Insurance Suggestion: Government Plan")
else:
    print("Insurance Suggestion: Premium Plan")

# ---------------- SIMULATION ----------------
choice=input("\nSimulate quitting smoking? (yes/no): ")
if choice.lower()=="yes" and smoker=="Yes":
    input_data['smoker']=le_smoker.transform(["No"])[0]
    new_cost=model.predict(input_data)[0]
    print("New cost after quitting smoking: ₹",round(new_cost,2))