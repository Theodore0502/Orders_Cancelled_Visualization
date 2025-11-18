# src/visualization.py

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.dates as mdates

def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def plot_monthly_cancellation_rate(monthly_df: pd.DataFrame, output_dir: Path):
    """
    Vẽ biểu đồ đường: tỷ lệ huỷ đơn theo tháng.
    """
    _ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        monthly_df["OrderMonth"],
        monthly_df["CancellationRate"],
        marker="o",
    )
    ax.set_title("Tỷ lệ huỷ đơn theo tháng")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Tỷ lệ huỷ đơn")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    out_path = output_dir / "monthly_cancellation_rate.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cancellation_by_category(df: pd.DataFrame, output_dir: Path, top_n: int = 10):
    """
    Vẽ bar chart: tỷ lệ huỷ đơn theo Category (top N theo số đơn).
    """
    _ensure_dir(output_dir)

    # Tính số đơn & tỷ lệ huỷ theo Category
    cat_stats = (
        df.groupby("Category")
          .agg(
              Orders=("OrderID", "nunique"),
              CancelledOrders=("Cancelled", "sum"),
          )
    )
    cat_stats["CancellationRate"] = cat_stats["CancelledOrders"] / cat_stats["Orders"]
    cat_stats = (
        cat_stats.sort_values("Orders", ascending=False)
                 .head(top_n)
                 .sort_values("CancellationRate", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(cat_stats.index, cat_stats["CancellationRate"])
    ax.set_title(f"Tỷ lệ huỷ đơn theo Category (Top {top_n} theo số đơn)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Tỷ lệ huỷ đơn")
    plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    out_path = output_dir / "cancellation_by_category.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cancellation_by_country(df: pd.DataFrame, output_dir: Path, top_n: int = 10):
    """
    Vẽ bar chart: tỷ lệ huỷ đơn theo Country (top N theo số đơn).
    """
    _ensure_dir(output_dir)

    country_stats = (
        df.groupby("Country")
          .agg(
              Orders=("OrderID", "nunique"),
              CancelledOrders=("Cancelled", "sum"),
          )
    )
    country_stats["CancellationRate"] = (
        country_stats["CancelledOrders"] / country_stats["Orders"]
    )
    country_stats = (
        country_stats.sort_values("Orders", ascending=False)
                     .head(top_n)
                     .sort_values("CancellationRate", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(country_stats.index, country_stats["CancellationRate"])
    ax.set_title(f"Tỷ lệ huỷ đơn theo Country (Top {top_n} theo số đơn)")
    ax.set_xlabel("Country")
    ax.set_ylabel("Tỷ lệ huỷ đơn")
    plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    out_path = output_dir / "cancellation_by_country.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cancellation_rate_with_forecast(
    monthly_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    output_dir: Path,
):
    _ensure_dir(output_dir)

    import matplotlib.dates as mdates
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 6))

    # ===== ĐƯỜNG THỰC TẾ (Actual) – màu xanh C0 =====
    ax.plot(
        monthly_df["OrderMonth"],
        monthly_df["CancellationRate"],
        marker="o",
        label="Actual",
    )

    # ===== ĐƯỜNG DỰ BÁO (Forecast) – màu cam C1, NỐI TỪ THÁNG CUỐI =====
    last_actual_date = monthly_df["OrderMonth"].iloc[-1]
    last_actual_rate = monthly_df["CancellationRate"].iloc[-1]

    forecast_dates = forecast_df["OrderMonth"]
    forecast_rates = forecast_df["ForecastCancellationRate"]

    # Ghép thêm điểm cuối actual vào đầu forecast để tạo đoạn nối
    all_forecast_dates = pd.concat(
        [pd.Series([last_actual_date]), forecast_dates],
        ignore_index=True,
    )
    all_forecast_rates = np.concatenate(
        [[last_actual_rate], forecast_rates]
    )

    ax.plot(
        all_forecast_dates,
        all_forecast_rates,
        marker="o",
        linestyle="--",
        label="Forecast",
    )

    # ===== FORMAT TRỤC, TIÊU ĐỀ =====
    ax.set_title("Tỷ lệ huỷ đơn theo tháng (thực tế & dự báo)")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Tỷ lệ huỷ đơn")

    # Hiển thị từng tháng cho rõ
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.autofmt_xdate()

    out_path = output_dir / "monthly_cancellation_rate_forecast.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    from pathlib import Path
    from src.preprocessing import load_and_preprocess_orders, compute_monthly_cancellation_rate

    data_path = Path("data/orders.csv")
    output_dir = Path("output/figures_test")

    df = load_and_preprocess_orders(data_path)
    monthly_df = compute_monthly_cancellation_rate(df)

    plot_monthly_cancellation_rate(monthly_df, output_dir)
    plot_cancellation_by_category(df, output_dir, top_n=5)
    plot_cancellation_by_country(df, output_dir, top_n=5)

    print("✅ Đã vẽ xong các biểu đồ test vào:", output_dir)
