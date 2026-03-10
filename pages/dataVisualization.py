import streamlit as st
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import joblib
st.header("Data Visualization :")
df = pd.read_csv("./StudentsPerformance.csv")
df['score']=(df['math score']+df['reading score']+df['writing score'])/3
df['performance']=df['score'].apply(lambda x: 1 if x>=50 else 0) 
df['performance_label'] = df['performance'].map({1:"Pass",0:"Fail"})
#boxplot for math,read,wirte score by performance
st.subheader("Score Distribution by Performance")
fig, ax = plt.subplots( nrows=1, ncols=3, figsize=(15,5))
sns.boxplot(x="performance_label", y="math score", data=df,ax=ax[0])
sns.boxplot(x="performance_label", y="reading score", data=df,ax=ax[1])
sns.boxplot(x="performance_label", y="writing score", data=df,ax=ax[2])
st.pyplot(fig)

#countplot for parental level of education
st.subheader("Parental Level of Education by Performance")
fig, ax = plt.subplots()
sns.countplot(x="parental level of education", hue="performance_label", data=df)
plt.xticks(rotation=45)
st.pyplot(fig)

#barplot for feature importance
st.subheader("Feature Importance")
model = joblib.load("./model.pkl")
feature_importance = model.feature_importances_
features=df.columns.tolist()[:5]
importance=pd.DataFrame({'feature':features,
                        'importance':feature_importance})
importance.sort_values(by='importance',ascending=False,inplace=True)
fig, ax = plt.subplots()
sns.barplot(x="importance", y="feature", data=importance,ax=ax)
st.pyplot(fig)
