import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("🎓 Student Performance Predictor")
st.header("Overview of the Project :")
st.write("Predict if a student will pass or fail based on their characteristics. The prediction is based on a machine learning model trained on the StudentsPerformance dataset. The model used in this project is a Random Forest Classifier, which is a powerful ensemble learning method that combines multiple decision trees to improve prediction accuracy and control overfitting. The model was trained on features such as gender, race/ethnicity, parental level of education, lunch type, and test preparation course to predict whether a student will pass (1) or fail (0) based on their average score across math, reading, and writing.")

df=pd.read_csv("StudentsPerformance.csv")
st.header("Dataset Preview :")
st.dataframe(df.head())
st.write("The dataset contains the following columns:")
st.write(df.columns.tolist())
st.write("The target variable is 'performance', which indicates whether a student passed (1) or failed (0) based on their average score across math, reading, and writing.")
st.write("we take the target variable as performance by taking average of math score, reading score and writing score and then we apply a threshold of 50 to classify students as pass or fail.")
df['score']=(df['math score']+df['reading score']+df['writing score'])/3
df['performance']=df['score'].apply(lambda x: 1 if x>=50 else 0)
pref=df['performance'].value_counts().rename(index={1:"Pass",0:"Fail"})
st.bar_chart(pref)



