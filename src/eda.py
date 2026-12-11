
import pandas as pd


def dataset_summary(df):
    print("\n--- Dataset Information ---")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum().sort_values(ascending=False).head(10))

    print("\nStatistical summary:")
    print(df.describe(include="all").T)


def monthly_sales(df):
    result = (
        df.groupby("month")["revenue"]
        .sum()
        .reset_index()
        .sort_values("month")
    )

    return result


def top_categories(df, n=10):
    category_column = (
        "product_category_name_english"
        if "product_category_name_english" in df.columns
        else "product_category_name"
    )

    result = (
        df.groupby(category_column)["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .reset_index()
    )

    return result


def top_states(df, n=10):
    result = (
        df.groupby("customer_state")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .reset_index()
    )

    return result


def order_status(df):
    return df["order_status"].value_counts().reset_index()


if __name__ == "__main__":

    df = pd.read_csv("data/processed/olist_analysis.csv")

    dataset_summary(df)

    print("\n--- Monthly Sales ---")
    print(monthly_sales(df).head(10))

    print("\n--- Top Categories ---")
    print(top_categories(df))

    print("\n--- Top States ---")
    print(top_states(df))

    print("\n--- Order Status ---")
    print(order_status(df))
