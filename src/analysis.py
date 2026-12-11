
import pandas as pd


# 1. Load processed dataset
def load_analysis_data():
    return pd.read_csv("data/processed/olist_analysis.csv")


# 2. Sales by month
def get_sales_by_month(df):
    result = (
        df.groupby("month")["revenue"]
        .sum()
        .reset_index()
        .sort_values("month")
    )

    return result


# 3. Top 10 product categories
def get_top_products(df):
    category_col = (
        "product_category_name_english"
        if "product_category_name_english" in df.columns
        else "product_category_name"
    )

    result = (
        df.dropna(subset=[category_col])
        .groupby(category_col)["revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    return result


# 4. Top 10 customer states
def get_top_states(df):
    result = (
        df.dropna(subset=["customer_state"])
        .groupby("customer_state")["revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    return result


# 5. Order status analysis
# Important: count each order only once.
def get_order_status(df):
    orders = df.drop_duplicates(subset=["order_id"])

    result = (
        orders["order_status"]
        .value_counts()
        .reset_index()
    )

    result.columns = ["order_status", "order_count"]

    return result


# 6. Average item price
def get_average_price(df):
    return round(df["price"].mean(), 2)


# 7. Average Order Value
# Uses item prices and excludes freight charges.
def get_average_order_value(df):
    order_values = (
        df.groupby("order_id")["revenue"]
        .sum()
    )

    return round(order_values.mean(), 2)


# 8. Total business metrics
def get_business_summary(df):
    return {
        "total_orders": int(df["order_id"].nunique()),
        "total_items_sold": int(df["order_item_id"].count()),
        "total_item_price_revenue": round(df["revenue"].sum(), 2),
        "average_item_price": get_average_price(df),
        "average_order_value": get_average_order_value(df)
    }


# 9. Improved category report
def get_category_report(df):

    category_col = (
        "product_category_name_english"
        if "product_category_name_english" in df.columns
        else "product_category_name"
    )

    # Remove rows without a category
    clean_df = df.dropna(subset=[category_col]).copy()

    # Revenue by category
    category_revenue = (
        clean_df.groupby(category_col)["revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    top_10 = category_revenue.head(10)

    # Revenue calculations
    total_revenue = clean_df["revenue"].sum()
    top_10_revenue = top_10.sum()
    top_3_revenue = top_10.head(3).sum()
    top_5_revenue = top_10.head(5).sum()

    # Home-related categories
    home_categories = [
        "bed_bath_table",
        "furniture_decor",
        "housewares",
        "garden_tools"
    ]

    home_revenue = clean_df[
        clean_df[category_col].isin(home_categories)
    ]["revenue"].sum()

    # Date range
    dates = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    start_date = dates.min()
    end_date = dates.max()

    # Business metrics
    total_orders = df["order_id"].nunique()
    total_items = df["order_item_id"].count()

    order_values = df.groupby("order_id")["revenue"].sum()
    average_order_value = order_values.mean()

    # Prepare report
    report = {
        "analysis_period": {
            "start_date": str(start_date.date()) if pd.notna(start_date) else None,
            "end_date": str(end_date.date()) if pd.notna(end_date) else None
        },

        "business_metrics": {
            "total_orders": int(total_orders),
            "total_items_sold": int(total_items),
            "total_item_price_revenue": round(total_revenue, 2),
            "average_order_value": round(average_order_value, 2)
        },

        "category_metrics": {
            "top_10_categories": [
                {
                    "category": category,
                    "revenue": round(float(revenue), 2)
                }
                for category, revenue in top_10.items()
            ],

            "top_10_revenue": round(top_10_revenue, 2),

            "top_3_share_of_top_10_percent": round(
                (top_3_revenue / top_10_revenue) * 100, 2
            ) if top_10_revenue else 0,

            "top_5_share_of_top_10_percent": round(
                (top_5_revenue / top_10_revenue) * 100, 2
            ) if top_10_revenue else 0,

            "top_10_share_of_total_revenue_percent": round(
                (top_10_revenue / total_revenue) * 100, 2
            ) if total_revenue else 0,

            "home_categories_revenue": round(home_revenue, 2)
        },

        "definitions": {
            "currency": "BRL (R$)",
            "revenue": "Sum of product item prices, excluding freight",
            "average_order_value": "Average order-level sum of item prices, excluding freight",
            "top_3_share": "Share of top 3 categories within the top 10",
            "top_5_share": "Share of top 5 categories within the top 10"
        }
    }

    return report


# 10. Run analysis directly
if __name__ == "__main__":

    df = load_analysis_data()

    print("\n========== BUSINESS SUMMARY ==========")
    print(get_business_summary(df))

    print("\n========== MONTHLY SALES ==========")
    print(get_sales_by_month(df).to_string(index=False))

    print("\n========== TOP PRODUCT CATEGORIES ==========")
    print(get_top_products(df).to_string(index=False))

    print("\n========== TOP CUSTOMER STATES ==========")
    print(get_top_states(df).to_string(index=False))

    print("\n========== ORDER STATUS ==========")
    print(get_order_status(df).to_string(index=False))

    print("\n========== CATEGORY REPORT ==========")
    print(get_category_report(df))
