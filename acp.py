import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Iris Dataset.csv")

print(df.head())

plt.figure(figsize=(8,6))
sns.barplot(x="Species", y="SepalLengthCm", data=df, ci=None)
plt.title("Average Sepal Length by Species")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="Species", data=df)
plt.title("Count of Each Species")
plt.show()

plt.figure(figsize=(8,6))
sns.boxplot(x="Species", y="SepalWidthCm", data=df)
plt.title("Sepal Width Distribution by Species")
plt.show()

plt.figure(figsize=(8,6))
sns.swarmplot(x="Species", y="SepalWidthCm", data=df)
plt.title("Sepal Width Swarm Plot by Species")
plt.show()

plt.figure(figsize=(8,6))
sns.histplot(df["SepalWidthCm"], kde=True)
plt.title("Distribution of Sepal Width")
plt.show()

sns.jointplot(x="SepalWidthCm", y="SepalLengthCm", data=df, kind="scatter")
plt.show()

sns.pairplot(df, hue="Species")
plt.show()