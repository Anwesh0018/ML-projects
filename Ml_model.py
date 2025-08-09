import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from yellowbrick.model_selection import FeatureImportances

# Define column names (based on the dataset's documentation)
column_names = [
    'Pregnancies', 
    'Glucose', 
    'BloodPressure', 
    'SkinThickness', 
    'Insulin', 
    'BMI', 
    'DiabetesPedigreeFunction', 
    'Age', 
    'Outcome'
]

# Reading the data by adding the columns
Diabetes = pd.read_csv("pima-indians-diabetes.csv",header=None,names=column_names)

# Splitting the data
x = Diabetes[["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]]

y = Diabetes['Outcome']

# Train Test Split
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

# Applying smote
smote = SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train,y_train)

# Create and Training the model
model = RandomForestClassifier(random_state=42)
model.fit(x_train_smote,y_train_smote)

# Tuning Hyper-Parameters
param_grid = {
    'n_estimators':[50, 100, 200],
    'max_depth':[None, 10, 20],
    'min_samples_split':[2,5],
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(x_train_smote, y_train_smote)
print("Best Params:",grid_search.best_params_)

# Predict the outcome
y_pred = model.predict(x_test)

# Evaluating the model
print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Confusion Matrix\n: ",confusion_matrix(y_test,y_pred))
print("Classification Report: ",classification_report(y_test,y_pred))

# plotting
# plt.figure(figsize=(20,10))
# plot_tree(model.estimators_[0],
#           feature_names=x.columns,
#           class_names=['No Diabetes', 'Diabetes'],
#           filled=True,
#           rounded=True)
# plt.show()

# vizualisation
viz = FeatureImportances(model, labels=x.columns)
viz.fit(x,y)
viz.show()

corr_matrix = Diabetes.corr()
print(corr_matrix['Outcome'].sort_values(ascending=False))
