"""
1.Import DecisionTreeClassifier from sklearn 
Create a model object and train it using fit()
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
#####################################################

model.fit(X_train, Y_train)
print("Model training completed")


#####################################################
# Question 2:Use the trained model to predict result for X_test.
#Display predicted values along with actual values.
######################################################
#####################################################
# Step 8: Evaluate the model
######################################################
print(Border)
print("Step 8: Evaluate the model")
print(Border)

Y_pread=model.predict(X_test)

print("Model evaluation(testing) complete")

print(Y_pread.shape)
print("Expected answer:")
print(Y_test)

print("Predicted answer:")
print(Y_pread)

#####################################################
# Question 3: Calculate model accuracy using accuracy_score.
#Display the result in percentage format
######################################################

#####################################################
# Step 9: Evaluate the model performance
######################################################
print(Border)
print("Step 9: Evaluate the model performance")
print(Border)

accuracy = accuracy_score(Y_test,Y_pread)

print("Accuracy of model is:",accuracy*100)



#####################################################
# Question 4:Generate confusion matrix using sklearn.
#Display it using ConfusionMatrixDisplay.
"""
Explain clearly:
True Positive
True Negative
False Positive
False Negative"""
######################################################
cm = confusion_matrix(Y_test,Y_pread)
print("Confusion_matrix:")
print(cm)
plt.plot()

plt.title("Confusion Matrix")
plt.show()
print("Classification Report")
print(classification_report(Y_test,Y_pread))

#####################################################
"""
Question 5:Calculate :
Training accuracy
Testing accuracy
Compare both and comment whether the model is overfiting or underfiting
"""
######################################################

train_pred = model.predict(X_train)
train_accuracy = accuracy_score(Y_train, train_pred)

print("Training Accuracy:", train_accuracy)

test_pred=model.predict(X_test)
test_accuracy = accuracy_score(Y_test,test_pred)

print("Testing Accuracy:", train_accuracy)
#####################################################
"""
Question 5:Train three Decision Tree models with:
max_depth=1
max_depth=3
max_depth=None

Compare their testing accuracies and write your observation
"""
######################################################
print(Border)
print("Step 6: Build the model")
print(Border)

print("We are going to used decisiontreeclassifier")

#####################################################
# Question 5: Compare Different max_depth values
#####################################################

depths = [1, 3, None]

for d in depths:
    print("-"*40)
    print("Model with max_depth =", d)

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=d,
        random_state=42
    )

    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)

    test_acc = accuracy_score(Y_test, y_pred)

    print("Testing Accuracy:", test_acc)

#####################################################
"""
Question:7.Use the trained model to predict result for a student with:
StudyHours=6
Attendance=85
PreviousScore=66
AssignmentsCompleted=7
SleepHours=7

Will the student Pass or Fail
Answer : 1 student pass
"""
#####################################################

new_record=np.array([[6,85,66,7,7]])

new_predict=model.predict(new_record)

print("Predicted Result:", new_predict)
