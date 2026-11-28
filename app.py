import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Placement Predictor", layout="centered")

FEATURES = [
    "CGPA",
    "Internships",
    "Programming_Foundation",
    "Communication_Skills",
    "Study_Hours_per_Day",
]

LABEL_MAPPING = {"High": "Good", "Medium": "Moderate", "Low": "Bad"}


@st.cache_resource
def load_resources():
  model = joblib.load("placement_model.pkl")
  scaler = joblib.load("scaler.pkl")
  encoders = joblib.load("label_encoders.pkl")
  return model, scaler, encoders


try:
  model, scaler, encoders = load_resources()
except Exception:
  st.error("Please run `train_model.py` first to generate model files.")
  st.stop()


def get_simple_recommendation(
    cgpa, internships, prog_skills, comm_skills, study_hours
):
  improvements = []
  if cgpa < 7.5:
    improvements.append("CGPA")
  if internships < 2:
    improvements.append("Internships")
  if prog_skills in ["Weak", "Average"]:
    improvements.append("Programming Foundation")
  if comm_skills < 70:
    improvements.append("Communication Skills")

  # 3 hours/day is considered sufficient; flag only if strictly under 3
  if study_hours < 3:
    improvements.append("Study Hours (aim for at least 3 hrs/day)")

  if not improvements:
    return "All parameters look strong! Maintain your current preparation."
  return f"Focus on improving: {', '.join(improvements)}."


st.title("🎓 Student Placement Predictor")

col1, col2 = st.columns(2)
with col1:
  cgpa = st.slider("CGPA", 4.0, 10.0, 7.5, step=0.05)
  internships = st.number_input(
      "Number of Internships", min_value=0, max_value=10, value=1, step=1
  )
  # Default value set to 3 hours
  study_hours = st.number_input(
      "Study Hours / Day (1 to 12)", min_value=1, max_value=12, value=3, step=1
  )

with col2:
  prog_skills = st.selectbox(
      "Programming Foundation", ["Weak", "Average", "Strong"]
  )
  comm_skills = st.slider("Communication Skills Score (0-100)", 0, 100, 70)

if st.button("Predict", type="primary", use_container_width=True):
  input_df = pd.DataFrame(
      [[cgpa, internships, prog_skills, comm_skills, study_hours]],
      columns=FEATURES,
  )

  input_df["Programming_Foundation"] = encoders[
      "Programming_Foundation"
  ].transform(input_df["Programming_Foundation"])
  input_scaled = scaler.transform(input_df)

  pred_idx = model.predict(input_scaled)[0]
  raw_label = encoders["Placement_Chance"].inverse_transform([pred_idx])[0]
  status = LABEL_MAPPING.get(raw_label, raw_label)

  st.markdown("---")

  if status == "Good":
    st.success(f"**Placement Status: {status}**")
  elif status == "Moderate":
    st.warning(f"**Placement Status: {status}**")
  else:
    st.error(f"**Placement Status: {status}**")

  advice = get_simple_recommendation(
      cgpa, internships, prog_skills, comm_skills, study_hours
  )
  st.info(f"💡 {advice}")
