import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_and_clean():
    df = pd.read_csv("data/train.csv")
    df = df.drop(columns=["Id", "GarageYrBlt"])

    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
                 "GarageType", "GarageFinish", "GarageQual", "GarageCond",
                 "BsmtExposure", "BsmtFinType2", "BsmtQual", "BsmtCond", "BsmtFinType1"]
    df[none_cols] = df[none_cols].fillna("None")

    df["LotFrontage"] = df["LotFrontage"].fillna(
        df.groupby("Neighborhood")["LotFrontage"].transform("median"))
    df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

    mask = (df["MasVnrArea"] > 0) & df["MasVnrType"].isnull()
    df = df[~mask]
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)
    df["MasVnrType"] = df["MasVnrType"].fillna("None")

    mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    df = df[~mask]

    assert df.isnull().sum().sum() == 0
    return df.reset_index(drop=True)

df = load_and_clean()
log_price = np.log1p(df["SalePrice"])      

print((log_price.index == df.index).all()) 
print(df["OverallQual"].corr(log_price))   


sns.histplot(df["SalePrice"],bins=20,kde=True)
plt.show()

df["SalePrice"].mean()
df["SalePrice"].median()
df["SalePrice"].mode()

df["SalePrice"].skew()

log_price = np.log1p(df["SalePrice"])
sns.histplot(log_price, bins=20, kde=True)
plt.show()

log_price.skew()

q1 = df["SalePrice"].quantile(0.25)
q3 = df["SalePrice"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
outliers_iqr = df[(df["SalePrice"] < lower) | (df["SalePrice"] > upper)]
print(len(outliers_iqr))

price = df["SalePrice"]
z = (price - price.mean()) / price.std()
outliers_z = df[z.abs() > 3]
print(len(outliers_z))

lq1, lq3 = log_price.quantile(0.25), log_price.quantile(0.75)
liqr = lq3 - lq1
lower_l, upper_l = lq1 - 1.5 * liqr, lq3 + 1.5 * liqr
print(((log_price < lower_l) | (log_price > upper_l)).sum())

sns.scatterplot(x="GrLivArea", y="SalePrice", data=df)

df[df["GrLivArea"] > 4000][["GrLivArea", "SalePrice", "SaleCondition", "OverallQual"]]

sns.scatterplot(x="GrLivArea", y="SalePrice", hue="SaleCondition", data=df)

corr = df.corr(numeric_only=True)["SalePrice"]
top = corr.drop("SalePrice").sort_values(key=abs, ascending=False)
print(top.head(10))

corr_log = df.corrwith(log_price, numeric_only=True).drop("SalePrice")
print(corr_log.sort_values(key=abs, ascending=False).head(10))

sns.pairplot(df, x_vars=["OverallQual","GrLivArea","GarageCars"], y_vars=["SalePrice"])

sns.boxplot(x="OverallQual", y="SalePrice", data=df)
sns.boxplot(x="GarageCars", y="SalePrice", data=df)
sns.boxplot(x="Neighborhood", y="SalePrice", data=df)
plt.xticks(rotation=90)
order=df.groupby("Neighborhood")["SalePrice"].median().sort_values().index
print(order)
print(df["GarageCars"].value_counts())

cols = top.head(8).index.tolist() + ["SalePrice"]   
corr_matrix = df[cols].corr()

plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True)
plt.show()

(df["1stFlrSF"] + df["2ndFlrSF"] + df["LowQualFinSF"] == df["GrLivArea"]).mean()

parts = df[["1stFlrSF", "2ndFlrSF", "LowQualFinSF", "GrLivArea"]]
C = parts.corr().to_numpy()
eigvals, eigvecs = np.linalg.eigh(C)
print(eigvals)

feature_cols = ["GarageArea", "GarageCars", "GrLivArea", "OverallQual",
                "FullBath", "1stFlrSF", "TotalBsmtSF", "YearRemodAdd"]

C = df[feature_cols].corr().to_numpy() 
eigvals, eigvecs = np.linalg.eigh(C)       

order = np.argsort(eigvals)[::-1]          
eigvals = eigvals[order]
eigvecs = eigvecs[:, order]                

share = eigvals / eigvals.sum()
print(np.round(eigvals, 3))
print(np.round(share, 3))
print(np.round(np.cumsum(share), 3))

print(pd.Series(eigvecs[:, 0], index=feature_cols).round(2))