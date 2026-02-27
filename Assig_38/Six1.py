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
# Question 5 :Plot of Histogram study hours
#########################################################

plt.hist(df["StudyHours"])
plt.title("Histogram of Study Hours")
plt.xlabel("StudyHours")
plt.ylabel("Attendance")


plt.grid(True)
plt.show()

