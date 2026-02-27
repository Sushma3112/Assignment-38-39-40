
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
print(df)
print("Dataset gets loaded succesfully...")
print("First five records :")
print(df.head())
print("Last five records :")
print(df.tail())

#########################################################
# Step 2 : Data Analysis (EDA)
#########################################################

print(Border)
print("Step 2 : Data analysis")
print(Border)

print("List of column")
print("Column name",list(df.columns))
print("Data Type of column")
print(type(df.columns))

#########################################################
# Question 2 : Total number of student each dataset 
#########################################################

total_student=len(df)
print("Total number of student:",total_student)

print("Count How many student passed (finalResult=1)")
print(df["FinalResult"].value_counts()[1] )

print("Count How many student Failed (finalResult=0)")
print(df["FinalResult"].value_counts()[0] )

