"""
10.Train model with:
max_depth=None

Calculate:
Training accuracy
testing accuracy

If training accuracy is 100% but accuracy is lower,explain why this happens
"""




from sklearn.tree import plot_tree
from sklearn import tree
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

#PerformanceIndex=(StudyHours * 2)+Attendance

df["PerformanceIndex"] = (df["StudyHours"] * 2) + df["Attendance"]

print(df[['StudyHours', 'Attendance', 'PerformanceIndex']].head())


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
    "PerformanceIndex"
   
]
X= df[feature_cols]
Y = df["FinalResult"]
print("X shape:",X.shape)
print("Y shape :",Y.shape)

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
    max_depth=2,    
    random_state=42

)

print(Border)
print("Step 6: Train the model")
print(Border)

#####################################################
# Step 7: Train the model
#####################################################

model.fit(X_train, Y_train)
print("Model training completed")

Y_pred = model.predict(X_test)




#Training Accuracy
train_pred = model.predict(X_train)
train_accuracy = accuracy_score(Y_train, train_pred)

print("Training Accuracy:", train_accuracy*100)
#Testing Accuracy
test_pred=model.predict(X_test)
test_accuracy = accuracy_score(Y_test,test_pred)

print("Testing Accuracy:", train_accuracy*100)