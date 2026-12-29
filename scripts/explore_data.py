"""Check products.csv and sales.csv before building the app."""
from pathlib import Path

import pandas as pd

# 1. Build paths from this file's location
ROOT = Path(__file__).resolve().parent.parent
products = pd.read_csv(ROOT / "data" / "products.csv")
sales = pd.read_csv(ROOT / "data" / "sales.csv")

# 2. Row count and category counts
print("= PRODUCTS =")
print("Rows:", len(products))
print("\nProducts per category:")
print(products["category"].value_counts())

# 3. Empty cells and duplicate IDs
print("\nEmpty cells:", products.isna().sum().sum())
print("Duplicate IDs:", products["product_id"].duplicated().sum())

# 4. Price range and stock counts
print("Price range:", products["price"].min(), "to", products["price"].max(), "BDT")
print("Out of stock:", (products["stock_qty"] == 0).sum())
print("Low stock (1-5):", products["stock_qty"].between(1, 5).sum())

# Extra checks for the sales data
print("\n= SALES =")
print("Rows:", len(sales))
print("Dates:", sales["date"].min(), "to", sales["date"].max())
print("Days:", sales["date"].nunique())
print("Empty cells:", sales.isna().sum().sum())
print("Negative sales:", (sales["units_sold"] < 0).sum())
unknown = ~sales["product_id"].isin(products["product_id"])
print("Unknown product IDs:", unknown.sum())