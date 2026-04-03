import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data= pd.read_csv(R"MLLab\exp9_knnAlgo\Iris.csv")
print("first 5 rows of dataset:")
print(data.head())

x=data.iloc[:,:-1]
y=data.iloc[:,-1]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=45
)

knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train,y_train)

y_pred = knn.predict(x_test)

print("\n Prediction Results:\n")

for i in range(len(y_test)):
    if y_test.iloc[i]==y_pred[i]:
        result="Correct"
    else:
        result="Wrong"
    print(f"Actual: {y_test.iloc[i]} | predicted: {y_pred[i]} | result: {result}")

accuracy=accuracy_score(y_test, y_pred)
print("\n Model Accuracy:", accuracy)
