import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from house_prices_eda.cleaning import load_and_clean


df = load_and_clean()
X = df.select_dtypes("number").drop(columns="SalePrice")
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

baseline = np.full(len(y_test), y_train.median())

model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)

for name,p in [("baseline",baseline),("linear",preds)]:
    print(name,
          round(mean_absolute_error(y_test,p)),
          round(root_mean_squared_error(y_test,p)),
          round(r2_score(y_test,p),3))

print("train R2:", round(model.score(X_train, y_train), 3))
print("test R2: ", round(model.score(X_test, y_test), 3))