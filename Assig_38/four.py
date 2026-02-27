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

print("Class Distribution (FinalResult)")
print(df["FinalResult"].value_counts() )

total_student=len(df)
print("Total number of student:",total_student)

print("Count How many student passed (finalResult=1)")
Passed_stud=df["FinalResult"].value_counts()[1]

PassedStudent_Average=Passed_stud/total_student*100
print("Persentage Passed Student:",PassedStudent_Average)

print("Count How many student Failed (finalResult=0)")
Fail_stud=df["FinalResult"].value_counts()[0] 

FailStudent_Average=Fail_stud/total_student*100
print("Persentage Failed Student:",FailStudent_Average)

print("Is dataset balance:The dataset is imbalanced because Passed Student contains " \
" more as compared to Failed Student")



