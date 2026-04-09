import pandas as pd
x = pd.read_csv(r"C:\Users\HUAWEI\OneDrive\Desktop\house prices.csv")
print(x)
print(x.info())     #rows columns
print(x.describe()) #conumn name
x = x.dropna()
x = pd.get_dummies(x)   #convert categorial features
print(x)

A = x[['sqft', 'bedrooms', 'bathrooms']]
B = x[['price by USD']]                              #feature selection

from sklearn.model_selection import train_test_split     #split data
A_train, A_test, B_train, B_test = train_test_split(A,B, test_size = 0.5, random_state = 40)

from sklearn.linear_model import LinearRegression     #trin model
model = LinearRegression()
model.fit(A_train, B_train)

B_prediction = model.predict(A_test)


from sklearn.metrics import mean_absolute_error, r2_score
print("Mean Absolute Error: ", mean_absolute_error(B_test, B_prediction))
print("R^2 Score: ", r2_score(B_test, B_prediction))    #closer the 1 the better

import matplotlib.pyplot as plt
plt.scatter(B_test, B_prediction)
plt.xlabel("Actual Price of the house: ")
plt.ylabel("Predicted Price of the house: ")
plt.title("Actual    vs     Predicted")
plt.show()


print(model.coef_)         #model interpretation
print(model.intercept_)

new_house = [[2000, 3,2,5,1,0]]
print(model.predict(new_house))
