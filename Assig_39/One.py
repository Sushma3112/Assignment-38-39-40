"""
1.Import DecisionTreeClassifier from sklearn 
Create a model object and train it using fit()
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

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
# Step 1:Build the model
######################################################
print(Border)
print("Step 6: Build the model")
print(Border)

print("We are going to used decisiontreeclassifier")

model =DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,    #hiper parameter tunning change value max_depth = 5 change accuracy
    random_state=42

)

#####################################################
# Step 7:Train the model
######################################################
print(Border)
print("Step 6: Train the model")
print(Border)

X_train=df[["StudyHours","Attendance"]]

Y_train=df[ "FinalResult"]


model.fit(X_train,Y_train)
print("Model training completed")