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

#########################################################
# Question 3 : Using pandas function calculate and display
#########################################################
print("Average Study hours")

total_student=len(df)
total_hours=df["StudyHours"].sum()

print("Total average study hours:",total_hours/total_student)

Average_attendence=df["Attendance"].mean()

print("Average of Attendence:",Average_attendence)

print("Maximum privious score:")
max_score=df["PreviousScore"].max()

print("Max score is:",max_score)

print("Minimum SleepHours score:")
min_score=df["SleepHours"].min()

print("Min score is:",min_score)