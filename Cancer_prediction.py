import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns

data = pd.read_csv("../input/breast-cancer-wisconsin-data/data.csv") # dataset
data.head()

# Cleaning the data
data.drop(['Unnamed: 32', "id"], axis=1, inplace=True)
data.diagnosis =[1 if value == "M" else 0 for value in data.diagnosis]

# turning  the target variable into categorical data
data['diagnosis'] = data['diagnosis'].astype('category',copy=False)
plot = data['diagnosis'].value_counts().plot(kind='bar', title="Class distributions \n(0: Benign | 1: Malignant)")
fig = plot.get_figure()

# Applying the logistic regression 

y = data["diagnosis"] 
X = data.drop(["diagnosis"], axis=1) 

# Normalizing the data 
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.30, random_state=42)
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

# Model evalutation
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
from sklearn.metrics import classification_report
print(classification_report(y_test,y_pred))