# main.py

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.preprocessing import load_and_preprocess_orders, compute_monthly_cancellation_rate
from src.visualization import (
    plot_monthly_cancellation_rate,
    plot_cancellation_by_category,
    plot_cancellation_by_country,
    plot_cancellation_rate_with_forecast,
)


def main():
    # -------------------------------
    # 1. Đường dẫn & chuẩn bị folder
    # -------------------------------
    data_path = Path("data/orders.csv")  # đổi tên cho giống file thật
    output_fig_dir = Path("output/figures")
    output_data_dir = Path("output/data")

    output_fig_dir.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------
    # 2. Đọc & tiền xử lý dữ liệu
    # -------------------------------
    print("📥 Đang đọc & tiền xử lý dữ liệu...")
    df = load_and_preprocess_orders(data_path)
    monthly_df = compute_monthly_cancellation_rate(df)

    print("Số dòng dữ liệu:", len(df))
    print("Số tháng:", len(monthly_df))
    print(monthly_df.head())

    # -------------------------------
    # 3. Trực quan hoá & lưu PNG
    # -------------------------------
    print("📊 Đang vẽ biểu đồ và lưu PNG...")

    plot_monthly_cancellation_rate(monthly_df, output_fig_dir)
    plot_cancellation_by_category(df, output_fig_dir, top_n=10)
    plot_cancellation_by_country(df, output_fig_dir, top_n=10)

    print(f"✅ Đã lưu biểu đồ vào folder: {output_fig_dir}")

    # -------------------------------
    # 4. Dự báo tỷ lệ huỷ đơn theo tháng
    #    sử dụng LinearRegression (Scikit-learn)
    # -------------------------------
    print("🤖 Đang huấn luyện mô hình hồi quy và dự báo...")

    # Biến độc lập: MonthIndex (0,1,2,...)
    X = monthly_df[["MonthIndex"]].values
    # Biến mục tiêu: CancellationRate
    y = monthly_df["CancellationRate"].values

    model = LinearRegression()
    model.fit(X, y)

    # Dự báo cho N tháng tiếp theo
    forecast_months = 3  # bạn có thể tăng lên 6, 12 tuỳ ý
    last_index = monthly_df["MonthIndex"].max()

    future_indices = np.arange(last_index + 1, last_index + 1 + forecast_months)

    # Tính ra các mốc tháng tương ứng (bắt đầu từ tháng sau tháng cuối cùng trong dữ liệu)
    last_month = monthly_df["OrderMonth"].max()
    future_months = pd.date_range(
        start=last_month + pd.offsets.MonthBegin(1),
        periods=forecast_months,
        freq="MS",
    )

    # Dự báo
    y_pred = model.predict(future_indices.reshape(-1, 1))

    forecast_df = pd.DataFrame({
        "OrderMonth": future_months,
        "MonthIndex": future_indices,
        "ForecastCancellationRate": y_pred,
    })

    print("📈 Dự báo tỷ lệ huỷ đơn cho các tháng tiếp theo:")
    print(forecast_df)

    # -------------------------------
    # 5. Lưu dữ liệu tổng hợp cho Power BI
    # -------------------------------
    # Gắn nhãn Actual / Forecast để vào Power BI tạo line chart
    actual_export = monthly_df[[
        "OrderMonth",
        "MonthIndex",
        "Orders",
        "CancelledOrders",
        "CancellationRate",
    ]].copy()
    actual_export["Type"] = "Actual"

    forecast_export = forecast_df.copy()
    forecast_export.rename(
        columns={"ForecastCancellationRate": "CancellationRate"},
        inplace=True,
    )
    forecast_export["Orders"] = None
    forecast_export["CancelledOrders"] = None
    forecast_export["Type"] = "Forecast"

    combined = pd.concat([actual_export, forecast_export], ignore_index=True)

    out_csv_path = output_data_dir / "monthly_cancellation_forecast.csv"
    combined.to_csv(out_csv_path, index=False)

    print(f"💾 Đã lưu file CSV cho Power BI tại: {out_csv_path}")

    # -------------------------------
    # 6. Vẽ biểu đồ có cả Actual + Forecast
    # -------------------------------
    plot_cancellation_rate_with_forecast(
        monthly_df=monthly_df,
        forecast_df=forecast_df,
        output_dir=output_fig_dir,
    )

    print("✅ Hoàn thành toàn bộ pipeline.")


if __name__ == "__main__":
    main()
