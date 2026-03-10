import streamlit as st
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
df=pd.read_csv("./StudentsPerformance.csv")
df['score']=(df['math score']+df['reading score']+df['writing score'])/3
df['performance']=df['score'].apply(lambda x: 1 if x>=50 else 0)
X=df.drop(columns=['math score','reading score','writing score','score','performance']) 
y=df['performance']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
le=LabelEncoder()
for col in X_train.columns:
    X_train[col]=le.fit_transform(X_train[col])
    X_test[col]=le.transform(X_test[col])

st.header("Model Information :")
st.write("The model used in this project is a Random Forest Classifier, which is a powerful ensemble learning method that combines multiple decision trees to improve prediction accuracy and control overfitting. The model was trained on features such as gender, race/ethnicity, parental level of education, lunch type, and test preparation course to predict whether a student will pass (1) or fail (0) based on their average score across math, reading, and writing.")

st.subheader("Model Performance :")
model = joblib.load("./model.pkl")
st.write(f"Accuracy: {model.score(X_test, y_test):.2f}")

st.subheader('classification report :')
y_pred=model.predict(X_test)
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df)
st.subheader('confusion matrix :')
st.write(confusion_matrix(y_test, model.predict(X_test)))
