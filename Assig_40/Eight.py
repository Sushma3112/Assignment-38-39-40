"""
Decision Tree Visualization

Use:

Visualize the tranied secision tree.
which feature appears at the root noode?
why do you thinkk that feature was selected first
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



# Plot the decision tree
plt.figure(figsize=(12,8))
tree.plot_tree(
    model,
    feature_names=X_train.columns,  # your feature names
    class_names=['Fail', 'Pass'],   # your target labels
    filled=True,
    rounded=True
)
plt.show()
root_feature_index = model.tree_.feature[0]
root_feature = X_train.columns[root_feature_index]
print(f"The root node feature is: {root_feature}")
