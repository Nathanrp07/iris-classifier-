from sklearn.datasets import load_iris
import os 
import matplotlib.pyplot as plt 
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
X= iris.data       # shape (150, 4)
y= iris.target     # shape (150,)
print(iris.feature_names, iris.target_names)

X_train, X_test , y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("predictions:", y_pred[:5])
print("True labels:", y_test[:5])

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

cm = confusion_matrix(y_test, y_pred)
os.makedirs("outputs", exist_ok=True)
disp = ConfusionMatrixDisplay(confusion_matrix=cm) 
disp.plot(cmap="Blues")
plt.savefig("outputs/confusion_matrix.png", bbox_inches="tight", dpi=300)
plt.close()
print("Confusion matrix saved to outputs/confusion_matrix.png")