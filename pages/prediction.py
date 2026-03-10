import joblib
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder  
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("./StudentsPerformance.csv")
df['score']=(df['math score']+df['reading score']+df['writing score'])/3
df['performance']=df['score'].apply(lambda x: 1 if x>=50 else 0)
df.drop(columns=['math score','reading score','writing score','score'],inplace=True)

# Load trained model
model = joblib.load("model.pkl")

# Input fields
gender = st.selectbox(
    "Gender",
    ["female", "male"]
)

race = st.selectbox(
    "Race/Ethnicity",
    ["group A","group B","group C","group D","group E"]
)

parent_edu = st.selectbox(
    "Parental Level of Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox(
    "Lunch Type",
    ["standard","free/reduced"]
)

test_prep = st.selectbox(
    "Test Preparation Course",
    ["none","completed"]
)

gender_map = {"female":0, "male":1}
race_map = {"group A":0,"group B":1,"group C":2,"group D":3,"group E":4}
parent_map = {
    "some high school":0,
    "high school":1,
    "some college":2,
    "associate's degree":3,
    "bachelor's degree":4,
    "master's degree":5
}
lunch_map = {"standard":0,"free/reduced":1}
test_map = {"none":0,"completed":1}
#convert to numpy array for prediction
features = np.array([[
    gender_map[gender],
    race_map[race],
    parent_map[parent_edu],
    lunch_map[lunch],
    test_map[test_prep]
]]) 

#prediction of test data
if st.button("Predict Performance"):
    prediction = model.predict(features)

    #result 
    if prediction[0] == 1:
        st.success(" Student likely to PASS")
        
    else:
        st.error(" Student likely to FAIL")

