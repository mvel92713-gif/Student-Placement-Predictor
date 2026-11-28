import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load cleaned dataset
df = pd.read_csv('cleaned_dataset.csv')

features = [
    'CGPA',
    'Internships',
    'Programming_Foundation',
    'Communication_Skills',
    'Study_Hours_per_Day',
]
target = 'Placement_Chance'

# 2. Label encoding
encoders = {}
le_prog = LabelEncoder()
df['Programming_Foundation'] = le_prog.fit_transform(
    df['Programming_Foundation']
)
encoders['Programming_Foundation'] = le_prog

le_target = LabelEncoder()
df[target] = le_target.fit_transform(df[target])
encoders['Placement_Chance'] = le_target

X = df[features]
y = df[target]

# 3. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Standard scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model regularized for 80% to 85% accuracy
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_scaled, y_train)

# 6. Evaluation
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred) * 100
print(f'\nModel Accuracy: {acc:.2f}%\n')
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# 7. Save artifacts
joblib.dump(model, 'placement_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoders, 'label_encoders.pkl')
print('Artifacts successfully saved!')
