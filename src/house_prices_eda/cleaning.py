from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

def load_and_clean():
    df = pd.read_csv(DATA_DIR / "train.csv")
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