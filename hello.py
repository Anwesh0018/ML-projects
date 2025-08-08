import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from pandas.plotting import scatter_matrix 
from sklearn.impute import SimpleImputer

housing = pd.read_csv("Data.csv")
# print(housing.head())
# print(housing.info())
# print(housing['CHAS'].value_counts())
# housing.hist(bins=50, figsize=(20,15))
# plt.show()

'''A written function present in scikit-learn'''
# def train_test_split(data, test_ratio):
#     shuffled = np.random.permutation(len(data))
#     test_set_size = int(len(data) * test_ratio)
#     test_indices = shuffled[:test_set_size]
#     train_indices = shuffled[test_set_size:]

#     return data.iloc[train_indices], data.iloc[test_indices]
train_set, test_set = train_test_split(housing,test_size=0.2,random_state=42)
# print(f"Rows in train set: {len(train_set)}\nRows in test set: {len(test_set)}")

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2,random_state=42)
for train_index, test_index in split.split(housing,housing['CHAS']):
    strat_train_set = housing.loc[train_index]
    strat_test_set = housing.loc[test_index]

# print(strat_train_set['CHAS'].value_counts())
# print(strat_test_set['CHAS'].value_counts())

# correlation matrix
corr_matrix = housing.corr()
# print(corr_matrix['MEDV'].sort_values(ascending=False))

attributes  = ["MEDV", "RM","ZN","LSTAT"]
scatter_matrix(housing[attributes], figsize=(15,8))

housing.plot(kind="scatter",x="RM",y="MEDV",alpha=0.5)
# plt.show()

a = housing.dropna(subset=["RM"])
print(a.shape)