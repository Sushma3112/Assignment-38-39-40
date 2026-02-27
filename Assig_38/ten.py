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
# Question 10 :Plot SleepHours against FinalResult.
#Does sleeping more gurantee success?Explain
#Sleeping more does not guarantee success
# the success is more study hours, attendance, and assignment completion.
#########################################################

pass_Data=df[df["FinalResult"]==1]["SleepHours"]
fail_Data=df[df["FinalResult"]==0]["SleepHours"]
plt.figure()
plt.boxplot([pass_Data,fail_Data],labels=["SleepHours", "FinalResult"])

plt.xlabel("Final Result")
plt.ylabel("Sleep Hours")
plt.title("Sleep Hours and Final Result")
#plt.legend()
plt.show()