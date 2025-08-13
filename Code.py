import statsmodels.api as sm
import numpy as np
import matplotlib.pyplot as pyplot
import seaborn as sns
##Q1
#load
duncan=sm.datasets.get_rdataset("Duncan","carData")
#histograms
#1.i
pyplot.hist(duncan.data.education)
pyplot.xlabel('education')
pyplot.ylabel('number of jobs')
pyplot.title('education histogram')
pyplot.hist(duncan.data.prestige)
pyplot.xlabel('prestige')
pyplot.ylabel('number of jobs')
pyplot.title('prestige histogram')
pyplot.hist(duncan.data.income)
pyplot.xlabel('income')
pyplot.ylabel('number of jobs')
pyplot.title('income histogram')
#scatter plots
#1.ii
pyplot.scatter(duncan.data.income,duncan.data.prestige)
pyplot.xlabel('income')
pyplot.ylabel('prestige')
pyplot.title('education vs prestige')
pyplot.scatter(duncan.data.education,duncan.data.prestige)
pyplot.xlabel('education')
pyplot.ylabel('prestige')
pyplot.title('education vs prestige')
#violin plots
#1.iii
sns.violinplot(x="type", y="income", data=duncan.data)
pyplot.title('income violin')
sns.violinplot(x='type', y='prestige', data=duncan.data)
pyplot.title('prestige violin')
sns.violinplot(x='type', y='education', data=duncan.data)

pyplot.title('education violin')
#1.1
model = sm.OLS(duncan.data["prestige"], sm.add_constant(duncan.data[["income",
"education"]]))
results = model.fit()
#1.2
#1.4
# Calculate the error terms
y=duncan.data["prestige"]
y_pred=results.predict()
errors = y - y_pred
# Plot the histogram of the error terms
pyplot.hist(errors)
pyplot.title("Histogram of Error Terms")
pyplot.xlabel("Value")
pyplot.ylabel("Frequency")
##Q2
#2.1
duncan.data['y'] = [1 if x == 'prof' else 0 for x in duncan.data['type']]
X = duncan.data[["income", "education", "prestige"]]
X = sm.add_constant(X)
y = duncan.data["y"]
#2.2
model = sm.Logit(y, X)
results=model.fit()
print(results.params)
print(results.pvalues)
#2.4a
X = duncan.data[['income']]
y = duncan.data['y']
X = sm.add_constant(X)
model2 = sm.Logit(y, X).fit()
#2.4b
X = duncan.data[['education']]
y = duncan.data['y']
X = sm.add_constant(X)
model3 = sm.Logit(y, X).fit()
#2.4c
X = duncan.data[['prestige']]
y = duncan.data['y']
X = sm.add_constant(X)
model4 = sm.Logit(y, X).fit()
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
##Q3
#3.1
# Setting seed value
np.random.seed(102030)
# Defining covariance and mean matrices
cov = [[1.0, 0.4, 0], [0.4, 1.5, 0], [0, 0, 2]]
mu = [5, 2, 1]
# Generating x1, x2, x3
N = 20
x1, x2, x3 = np.random.multivariate_normal(mu, cov, N).T
#3.2
# Generating y
y_true = 10 + x1 + 5*x2 + 3*x3 + np.random.normal(0, 1, N)
#3.3
B = 1000
boot_y = np.zeros((B, N))
boot_x = np.zeros((B, N, 2))
for b in range(B):
sample_idx = np.random.choice(N, size=N, replace=True)
boot_x[b, :, :] = np.stack((x1[sample_idx], x2[sample_idx]), axis=1)
boot_y[b, :] = y_true[sample_idx]
#3.4
beta = np.zeros((B, 3))
for b in range(B):
X = sm.add_constant(boot_x[b, :, :])
y = boot_y[b, :]
model = sm.OLS(y, X)
result = model.fit()
beta[b, :] = result.params
#3.5
plt.hist(beta[:, 0], bins=30)
plt.xlabel("beta0")
plt.hist(beta[:, 1], bins=30)
plt.xlabel("beta1")
plt.hist(beta[:, 2], bins=30)
plt.xlabel("beta2")
#3.6
#3.6.1
# Setting seed value for reproducibility
np.random.seed(102030)
# Defining covariance and mean matrices for generating data
cov = [[1.0, 0.4, 0], [0.4, 1.5, 0], [0, 0, 2]]
mu = [5, 2, 1]
# Generating independent variables x1, x2, x3
N = 1000
x1, x2, x3 = np.random.multivariate_normal(mu, cov, N).T
#3.6.2
# Generating y
y_true = 10 + x1 + 5*x2 + 3*x3 + np.random.normal(0, 1, N)
#3.7.3
B = 1000
boot_y = np.zeros((B, N))
boot_x = np.zeros((B, N, 2))
for b in range(B):
sample_idx = np.random.choice(N, size=N, replace=True)
boot_x[b, :, :] = np.stack((x1[sample_idx], x2[sample_idx]), axis=1)
boot_y[b, :] = y_true[sample_idx]
#3.7.4
beta = np.zeros((B, 3))
for b in range(B):
X = sm.add_constant(boot_x[b, :, :])
y = boot_y[b, :]
model = sm.OLS(y, X)
result = model.fit()
beta[b, :] = result.params
#3.7.5
plt.hist(beta[:, 0], bins=30)
plt.xlabel("beta0")
plt.hist(beta[:, 1], bins=30)
plt.xlabel("beta1")
plt.hist(beta[:, 2], bins=30)
plt.xlabel("beta2")
#3.8
X = sm.add_constant(np.stack((x1, x2, (x1 + x2)/2), axis=1))
y = y_true
model = sm.OLS(y, X)
result = model.fit()
import statsmodels.api as sm
import matplotlib.pyplot as plt
##Q4
#4.1
# Load Nile dataset
nile = sm.datasets.get_rdataset("Nile").data
# Plot annual flow of the river
plt.plot(nile["time"], nile["value"])
plt.xlabel("year")
plt.ylabel("Annual flow (10^8m^3)")
plt.title("Annual flow of the river Nile from 1871 to 1970")
#4.2
fig, axes = plt.subplots(2, 1, figsize=(8, 6))
sm.graphics.tsa.plot_acf(nile['value'], lags=30, ax=axes[0])
sm.graphics.tsa.plot_pacf(nile['value'], lags=30, ax=axes[1])
#4.5
import statsmodels.api as sm
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_squared_error
from math import sqrt
nile = sm.datasets.get_rdataset("Nile").data
train_data = nile.loc[nile['time'] < 1966]['value']
test_data = nile.loc[nile['time'] >= 1966]['value']
p = 2
# Train the AR model
model = AutoReg(train_data, lags=p)
results = model.fit()
# Forecast the out-of-sample data
predictions = results.predict(start=len(train_data), end=len(train_data)+len(test_data)-
1)
# Calculate the root mean squared error (rmse)
rmse = sqrt(mean_squared_error(test_data, predictions))
####Q5
######5.1
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
# Load the dataset
data = pd.read_csv('dataset.csv')
# Split the data into training and test sets (70%-30%)
X = data.drop(['ID_code', 'target'], axis=1)
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
# Add an intercept to the training data
X_train = sm.add_constant(X_train)
# Fit a logistic regression model using Logit from statsmodels
model = sm.Logit(y_train, X_train)
result = model.fit()
# Add an intercept to the test data
X_test = sm.add_constant(X_test)
# Make predictions on the test set
y_pred = result.predict(X_test)
# Calculate the AUC for the test sample
auc = roc_auc_score(y_test, y_pred)
#######5.2
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
# Load the dataset
data = pd.read_csv('dataset.csv')
# Split the data into features and target
X = data.drop(['ID_code', 'target'], axis=1)
y = data['target']
# Add an intercept to the data
X = sm.add_constant(X)
# Initialize a KFold object with 5 splits
kf = KFold(n_splits=5)
# Initialize a list to store the AUC for each fold
aucs = []
# Perform 5-fold cross-validation
for train_index, test_index in kf.split(X):
# Split the data into training and test sets
X_train, X_test = X.iloc[train_index], X.iloc[test_index]
y_train, y_test = y.iloc[train_index], y.iloc[test_index]
# Fit a logistic regression model using Logit from statsmodels
model = sm.Logit(y_train, X_train)
result = model.fit()
# Make predictions on the test set
y_pred = result.predict(X_test)
# Calculate the AUC for the test sample
auc = roc_auc_score(y_test, y_pred)
aucs.append(auc)
# Calculate the average and standard deviation of the AUCs
auc_mean = np.mean(aucs)
auc_std = np.std(aucs)
##5.3, 5.4
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
# Load the dataset
data = pd.read_csv('dataset.csv')
# Split the data into features and target
X = data.drop(['ID_code', 'target'], axis=1)
y = data['target']
# Initialize a KFold object with 5 splits
kf = KFold(n_splits=5)
# Initialize a list to store the AUC for each fold and each number of factors
aucs = []
# Perform PCA with different numbers of factors
for n_factors in [20, 50, 100]:
# Initialize a PCA object with n_factors components
pca = PCA(n_components=n_factors)
# Fit the PCA on the whole dataset and transform it
X_pca = pca.fit_transform(X)
# Add an intercept to the data
X_pca = sm.add_constant(X_pca)
# Initialize a list to store the AUC for each fold
aucs_n_factors = []
# Perform 5-fold cross-validation
for train_index, test_index in kf.split(X_pca):
# Split the data into training and test sets
X_train, X_test = X_pca[train_index], X_pca[test_index]
y_train, y_test = y.iloc[train_index], y.iloc[test_index]
# Fit a logistic regression model using Logit from statsmodels
model = sm.Logit(y_train, X_train)
result = model.fit()
# Make predictions on the test set
y_pred = result.predict(X_test)
# Calculate the AUC for the test sample
auc = roc_auc_score(y_test, y_pred)
aucs_n_factors.append(auc)
# Store the AUCs for this number of factors
aucs.append(aucs_n_factors)
# Create a DataFrame to store the results in a table
results = pd.DataFrame(columns=['Factors', 'Avg AUC', 'Std AUC'])
# Fill out the table with the results
for i, n_factors in enumerate([20, 50, 100]):
auc_mean = np.mean(aucs[i])
auc_std = np.std(aucs[i])
results.loc[len(results)] = [n_factors, auc_mean, auc_std]
####Q6
import numpy as np
import pandas as pd
import statsmodels.api as sm
# Load data
data = np.load('2sls.npy')
Y = data[0, :]
X = data[1, :]
Z = data[2, :]
# 6.1 Assess strength of instrumental variable Z
model = sm.OLS(X, Z)
results = model.fit()
f_stat = results.fvalue
print(f'F-statistic: {f_stat}')
# 6.2 Estimate X_hat = E[X|Z]
X_hat = results.predict(Z)
# Create summary table for first stage regression
summary_table = pd.DataFrame({'Coefficient': results.params,
'Standard Error': results.bse,
't-value': results.tvalues,
'p-value': results.pvalues})
# 6.3 Fit model in equation 1 with estimated values from 2.2
model = sm.OLS(Y, sm.add_constant(X_hat))
results = model.fit()
summary_table = pd.DataFrame({'Coefficient': results.params,
'Standard Error': results.bse,
't-value': results.tvalues,
'p-value': results.pvalues})
# 6.4 Derive expression for reduced model and estimate beta_1
model_reduced = sm.OLS(Y, sm.add_constant(Z))
results_reduced = model_reduced.fit()
beta_1_reduced = results_reduced.params[1] / results.params[1]