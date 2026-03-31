import pandas as pd
df = pd.read_csv("MLLab\exp-05-naive-bayes-classifier-algorithm-ABHINAVV02\Exp5\Results.csv")
total_samples = len(df)
classes = df["Result"].unique()
prior = {}
for c in classes:
    prior[c] = len(df[df["Result"] == c]) / total_samples
def likelihood(feature, value, class_label):
    feature_values = df[feature].unique()
    k = len(feature_values)
    class_data = df[df["Result"] == class_label]
    count = len(class_data[class_data[feature] == value])
    N = len(class_data)
    return (count + 1) / (N + k)
def predict(study_hours, attendance):
    probabilities = {}
    for c in classes:
        p_class = prior[c]
        p_hours = likelihood("StudyHours", study_hours, c)
        p_att = likelihood("Attendance", attendance, c)
        probabilities[c] = p_class * p_hours * p_att
    return probabilities
study = input("Enter Study Hours (High/Medium/Low): ").capitalize()
att = input("Enter Attendance (Good/Poor): ").capitalize()
result = predict(study, att)
prediction = max(result, key=result.get)
res = f"Posterior Probabilities: {result}\nFinal Prediction: Student will {prediction}"
print(res)

# output written to an external file
with open("MLLab\exp-05-naive-bayes-classifier-algorithm-ABHINAVV02\Exp5\output.txt", "w") as f:
    f.write(res)
