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
# Question 9 :Create a plot showing relationship between Assignments Completed and FinalResult Explain Your observation
#########################################################

pass_Data=df[df["FinalResult"]==1]["AssignmentsCompleted"]
fail_Data=df[df["FinalResult"]==0]["AssignmentsCompleted"]
plt.figure()
plt.boxplot([pass_Data,fail_Data],labels=["Fail", "Pass"])

plt.title("Assignments Completed and FinalResult ")
plt.xlabel("Assignments Completed")
plt.ylabel("FinalResult")

plt.show()