"""

Write a single structured Python program that performs:

1. Dataset loading
2. Data analysis
3.Visualization 
4.Train-test split
5.Model training
6.Prediction
7.Accuracy calculation
8.Confusion matrix generation
9.Final conclusion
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
"""
#########################################################
# Step 1 : Load the dataset
#########################################################

df = pd.read_csv("student_performance_ml.csv")

#########################################################
# Step 2 :Data analysis
#########################################################

Shape → number of rows and columns

Missing values → ensures clean data

Class distribution → how many pass and fail

Statistical summary → mean, min, max, etc.
#Decide Independent & Dependent variable
X = df[["StudyHours","Attendance","PreviousScore",
        "AssignmentsCompleted","SleepHours"]]

Y = df["FinalResult"]
#########################################################
# Step 3 :Visualization
#########################################################

See relationship between variables

Understand separation between Pass and Fail students


#########################################################
# Step 4:Train-test split
#########################################################
80% - Training Data

20% - Testing Data

#########################################################
# Step 5:Model training
#########################################################

model = DecisionTreeClassifier(

    criterion="gini",
    max_depth=4,    
    random_state=42
)
model.fit(X_train, Y_train)
#########################################################
# Step 6:Prediction
#########################################################

Y_pread=model.predict(X_test)

#########################################################
# Step 7:Accuracy calculation
#########################################################
accuracy = accuracy_score(Y_test,Y_pread)

#########################################################
# Step 8:Confusion matrix generation
#########################################################
            Predicted
            0     1
Actual 0   TN    FP
       1   FN    TP

TP - Correct Pass

TN - Correct Fail
 
FP -Predicted Pass but Fail

FN -Predicted Fail but Pass
confusion_matrix(Y_test,Y_pread)

#########################################################
# Step 9:.Final conclusion
#########################################################

If testing accuracy is high and close to training accuracy:

"""