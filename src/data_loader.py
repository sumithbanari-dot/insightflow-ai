
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw")

FILES = {
    "orders": "olist_orders_dataset",
    "items": "olist_order_items_dataset",
    "customers": "olist_customers_dataset",
    "products": "olist_products_dataset",
    "sellers": "olist_sellers_dataset",
    "payments": "olist_order_payments_dataset",
    "reviews": "olist_order_reviews_dataset",
    "geolocation": "olist_geolocation_dataset",
    "category_translation": "product_category_name_translation"
}


def load_file(filename):
    for extension in [".xlsx", ".xls", ".csv"]:
        path = DATA_PATH / (filename + extension)

        if path.exists():
            if extension == ".csv":
                return pd.read_csv(path)
            return pd.read_excel(path)

    raise FileNotFoundError(f"File not found: {filename}")


def load_all_data():
    data = {}

    for key, filename in FILES.items():
        data[key] = load_file(filename)

    return data
