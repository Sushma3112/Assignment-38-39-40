"""
1.After traning the Decision Tree model,use:
model.feature_importances_

*Display importance score of each feature
*which feature contributes the most in predicting   FinalResult?

*Which feature contributes the least
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import numpy as np

from sklearn.metrics import(
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

Border="-"*40

#########################################################
# Step 1 : Load the dataset
#########################################################

print(Border)
print("Step 1 : Load the dataset")
print(Border)

loadDataPath= "student_performance_ml.csv"
df= pd.read_csv(loadDataPath)
#print(df)
print("Dataset gets loaded succesfully...")

#####################################################
# Step 2:Data Analysis(EDA)
######################################################
print(Border)
print("Step 2: Data Anaylsis")
print(Border)

print("Shape of dataset:",df.shape) 
print("Column Names:",list(df.columns)) 

print("Missing values (Per Column)")
print(df["FinalResult"])
print(df.isnull().sum()) #sequential function

print("Class Distribution (FinalResult count)")

print(df["FinalResult"].value_counts())

print("Statical Report of dataset")
print(df.describe())

#####################################################
# Step 3:Decide Independent & Dependent variable
######################################################
print(Border)
print("Step 2: Decide Independent & Dependent variable")
print(Border)

# Independent variable of 
feature_cols=[
    "StudyHours",
    "Attendance",
    "PreviousScore",
    "AssignmentsCompleted",
    "SleepHours"
    
]
X= df[feature_cols]
Y = df["FinalResult"]
print("X shape:",X.shape)
print("Y shape :",Y.shape)

#####################################################
# Step 4:Visualization of Dataset
######################################################
print(Border)
print("Step 2: Visualization of Dataset")
print(Border)


plt.figure(figsize=(7,5))
df["StudyHours"],df["PreviousScore"]
for sp in df["FinalResult"].unique():
    temp = df[df["FinalResult"]== sp]
    plt.scatter(temp["StudyHours"],temp["PreviousScore"],label =sp)

plt.title("Iris:StudyHours va PreviousScore")
plt.xlabel("StudyHours")
plt.ylabel("PreviousScore")

plt.legend()
plt.grid(True)
plt.show()

#####################################################
# Step 5:Split the dataset training and testing
######################################################
print(Border)
print("Step 2: Split the dataset training and testing")
print(Border)

# Test size = 20%

# Train size = 80%

X_train,X_test, Y_train,Y_test=train_test_split(
    X,
    Y,
    test_size=0.5,
    random_state=42

)
print("X-Independent:",X.shape)
print("X-dependent:",Y.shape)

print("Data spliting activity don:")
print("X_train:",X_train.shape)
print("X_test:",X_test.shape)
print("Y_train :",Y_train.shape)
print("Y_test : ",Y_test.shape)

#####################################################
# Step 6:Build the model
######################################################
print(Border)
print("Step 6: Build the model")
print(Border)

print("We are going to used decisiontreeclassifier")

model =DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,    
    random_state=42

)

print(Border)
print("Step 6: Train the model")
print(Border)

#####################################################
# Step 7: Train the model
#Display importance score of each feature
#####################################################

model.fit(X_train, Y_train)
print("Model training completed")

importance_score=model.feature_importances_
print(importance_score)

#####################################################
# which feature contributes the most in predicting   
# FinalResult?which feature contributes the most in predicting FinalResult?
#####################################################
feature_importance = pd.Series(importance_score, index=X.columns)

print(feature_importance.sort_values(ascending=False))

#Attendance is most predicting of finalResult because importance_score is 1.0 other is 0.0
#####################################################
#Which feature contributes the least
#Answer
#StudyHours              0.0
#PreviousScore           0.0
#AssignmentsCompleted    0.0
#SleepHours              0.0
#####################################################
