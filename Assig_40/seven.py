"""
7.Train model using 

random_state=0
random_state=10
random_state=42
compare testing accuracy.
Does the result change?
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

#Remove the column SleepHours from the dataset
df = df.drop(["SleepHours"], axis=1)

print(df)


#####################################################
# Step 3:Decide Independent & Dependent variable
######################################################
print(Border)
print("Step 2: Decide Independent & Dependent variable")
print(Border)

# Independent variable of 
X = df[["StudyHours", "Attendance"]]
Y = df["FinalResult"]

print("X shape:", X.shape)
print("Y shape:", Y.shape)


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
    #max_depth=0.2,    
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
#####################################################
# Step 8: Evaluate the model
######################################################
print(Border)
print("Step 8: Evaluate the model")
print(Border)

Y_pred=model.predict(X_test)

print("Model evaluation(testing) complete")

print(Y_pred.shape)
print("Expected answer:")
print(Y_test)

print("Predicted answer:")
print(Y_pred)


states = [0, 10, 42]

for s in states:
    print("-"*40)
    print("Model with random_state =", s)

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=2,
        random_state=s
    )

    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)

    test_acc = accuracy_score(Y_test, y_pred)

    print("Testing Accuracy:", test_acc)

