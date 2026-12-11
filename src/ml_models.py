
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# 1. Prepare monthly sales data
def prepare_monthly_sales(df):

    data = df.copy()

    data["order_purchase_timestamp"] = pd.to_datetime(
        data["order_purchase_timestamp"],
        errors="coerce"
    )

    data = data.dropna(subset=["order_purchase_timestamp"])

    data["month"] = (
        data["order_purchase_timestamp"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        data.groupby("month")["revenue"]
        .sum()
        .reset_index()
        .sort_values("month")
    )

    return monthly


# 2. Create lag features
def create_features(monthly):

    data = monthly.copy()

    data["lag_1"] = data["revenue"].shift(1)
    data["lag_2"] = data["revenue"].shift(2)
    data["lag_3"] = data["revenue"].shift(3)

    data = data.dropna().reset_index(drop=True)

    return data


# 3. Train and evaluate Random Forest
def get_forecast_report(df):

    monthly = prepare_monthly_sales(df)

    if len(monthly) < 7:
        raise ValueError(
            "At least 7 months of sales data is required."
        )

    features = create_features(monthly)

    X = features[["lag_1", "lag_2", "lag_3"]]
    y = features["revenue"]

    # Chronological 80:20 split
    split_index = int(len(features) * 0.8)

    if split_index < 2 or split_index >= len(features):
        raise ValueError(
            "Not enough monthly data for train/test evaluation."
        )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # Train model for evaluation
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    # Actual vs predicted results
    test_results = pd.DataFrame({
        "month": features["month"].iloc[split_index:].values,
        "actual_revenue": y_test.values,
        "predicted_revenue": predictions
    })

    # Train a final model using all available historical data
    final_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    final_model.fit(X, y)

    # Predict the next month using the latest 3 months
    latest = monthly["revenue"].tail(3).values

    next_month_input = pd.DataFrame([{
        "lag_1": latest[-1],
        "lag_2": latest[-2],
        "lag_3": latest[-3]
    }])

    next_month_prediction = final_model.predict(
        next_month_input
    )[0]

    next_month = (
        monthly["month"].max() + pd.offsets.MonthBegin(1)
    )

    # Calculate recent sales trend
    if len(monthly) >= 6:

        previous_three = monthly["revenue"].iloc[-6:-3].mean()
        latest_three = monthly["revenue"].iloc[-3:].mean()

        if latest_three > previous_three:
            trend = "Increasing"
        elif latest_three < previous_three:
            trend = "Decreasing"
        else:
            trend = "Stable"

        trend_change = (
            ((latest_three - previous_three) / previous_three) * 100
            if previous_three != 0 else 0
        )

    else:
        trend = "Insufficient data"
        trend_change = 0

    return {
        "monthly_sales": monthly,
        "test_results": test_results,
        "mae": round(float(mae), 2),
        "next_month": next_month.strftime("%Y-%m"),
        "next_month_prediction": round(float(next_month_prediction), 2),
        "trend": trend,
        "trend_change_percent": round(float(trend_change), 2)
    }


# 4. Keep compatibility with the existing AI Agent
def forecast_sales(df):

    report = get_forecast_report(df)

    return (
        report["next_month_prediction"],
        report["mae"]
    )


# 5. Test independently
if __name__ == "__main__":

    df = pd.read_csv("data/processed/olist_analysis.csv")

    report = get_forecast_report(df)

    print("\n===== SALES FORECAST REPORT =====")

    print("\nHistorical Monthly Sales:")
    print(report["monthly_sales"].tail(6).to_string(index=False))

    print("\nModel Evaluation:")
    print("MAE:", report["mae"])

    print("\nActual vs Predicted:")
    print(report["test_results"].to_string(index=False))

    print("\nNext Month Forecast:")
    print(report["next_month"])
    print(f"R$ {report['next_month_prediction']:,.2f}")

    print("\nSales Trend:")
    print(report["trend"])

    print(
        "Trend Change:",
        report["trend_change_percent"],
        "%"
    )
