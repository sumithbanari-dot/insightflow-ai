
import pandas as pd


def customer_inactivity(df):

    # Remove duplicate order-item rows
    orders = df.drop_duplicates(
        subset=["order_id", "customer_unique_id"]
    )

    # Customer-level metrics
    customers = orders.groupby("customer_unique_id").agg(
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("price", "sum")
    ).reset_index()

    # Reference date
    reference_date = orders["order_purchase_timestamp"].max()

    customers["recency"] = (
        reference_date - customers["last_purchase"]
    ).dt.days

    # Inactivity classification
    customers["status"] = customers["recency"].apply(
        lambda days: "Inactive" if days > 90 else "Active"
    )

    # Risk categories
    customers["risk"] = customers["recency"].apply(
        lambda days: (
            "High" if days > 180
            else "Medium" if days > 90
            else "Low"
        )
    )

    return customers


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/olist_analysis.csv",
        parse_dates=["order_purchase_timestamp"]
    )

    customers = customer_inactivity(df)

    print("\nCustomer Analysis:")
    print(customers.head())

    print("\nCustomer Status:")
    print(customers["status"].value_counts())

    print("\nCustomer Risk:")
    print(customers["risk"].value_counts())

    customers.to_csv(
        "data/processed/customer_analysis.csv",
        index=False
    )

    print("\nCustomer analysis saved!")
