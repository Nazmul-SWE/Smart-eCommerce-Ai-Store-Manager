# Data prompts

The datasets are fictional. The prompts below are basic descriptions of each
dataset, written afterwards, not a record of the original wording.

## products.csv
Generate 100 fictional products for an online store as CSV with these columns:
product_id, name, category, price, stock_qty, color, tags, description.
Use IDs P101 to P200 and 6 categories: Footwear, Electronics, Home, Beauty,
Clothing, Accessories. Prices in BDT between 300 and 60000. Make some products
out of stock and some with only 1 to 5 left. Write one sentence of description
for each. Output only the CSV.

## sales.csv
Generate 60 days of fictional daily sales as CSV with these columns:
date, product_id, units_sold. Use the product IDs from products.csv.
Output only the CSV.

## Correction to sales.csv (28 Dec 2026)
Ten steadily selling, in-stock products had no sales in the final days of the data.
Claude refilled those days (53 rows, 20-27 Dec) with values sampled from each
product's own earlier sales. P175 and P186 were left at zero as slow sellers.