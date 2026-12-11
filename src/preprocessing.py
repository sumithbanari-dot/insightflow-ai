
import pandas as pd
from src.data_loader import load_all_data


def prepare_data():

    data = load_all_data()

    orders = data["orders"]
    items = data["items"]
    customers = data["customers"]
    products = data["products"]
    categories = data["category_translation"]

    # Remove duplicate records
    orders = orders.drop_duplicates(subset="order_id")
    items = items.drop_duplicates()
    customers = customers.drop_duplicates(subset="customer_id")
    products = products.drop_duplicates(subset="product_id")

    # Convert order date
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce"
    )

    # Merge orders with items
    df = orders.merge(items, on="order_id", how="inner")

    # Merge customer information
    df = df.merge(customers, on="customer_id", how="left")

    # Merge product information
    df = df.merge(products, on="product_id", how="left")

    # Translate product categories
    df = df.merge(
        categories,
        on="product_category_name",
        how="left"
    )

    # Create revenue column
    df["revenue"] = df["price"]

    # Create month column
    df["month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

    # Save processed dataset
    output_path = "data/processed/olist_analysis.csv"

    df.to_csv(output_path, index=False)

    print("Data preparation completed!")
    print("Final shape:", df.shape)
    print("Saved to:", output_path)

    return df


if __name__ == "__main__":
    df = prepare_data()

    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum().sort_values(ascending=False).head(10))
