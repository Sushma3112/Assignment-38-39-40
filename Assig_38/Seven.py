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
# Question 5 :Create scatter plot of:
# study hours vs prieavious score
#########################################################
"""
#pass color green
plt.scatter(
    df["StudyHours"],
    df["PreviousScore"],
    c=df["FinalResult"],
    cmap="gwr")   # Blue-Red colormap
"""
#OR Fail color red
colors = df["FinalResult"].map({0: "red", 1: "green"})
plt.scatter(df["StudyHours"],df["PreviousScore"], c=colors,label="Final Result (0=Fail, 1=Pass)")

plt.title("Study Hours vs Previous Score")
plt.xlabel("StudyHours")
plt.ylabel("Attendance")
plt.colorbar()
plt.legend()
plt.grid(True)
plt.show()