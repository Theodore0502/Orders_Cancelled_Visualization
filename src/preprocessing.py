# src/preprocessing.py

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


def load_and_preprocess_orders(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Đọc dữ liệu đơn hàng, xử lý cơ bản:
    - Parse OrderDate sang datetime
    - Chuẩn hoá cột Cancelled về kiểu int (0/1)
    - Tạo cột OrderMonth (đầu tháng) để nhóm theo tháng
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # Chuyển OrderDate sang datetime
    df["OrderDate"] = pd.to_datetime(df["OrderDate"])

    # Cột Cancelled đã có trong dataset (0/1) -> đảm bảo là int
    if "Cancelled" in df.columns:
        df["Cancelled"] = df["Cancelled"].astype(int)
    else:
        # Nếu dataset không có cột này thì suy ra từ FinalStatus
        df["Cancelled"] = (df["FinalStatus"].str.lower() == "cancelled").astype(int)

    # Tạo cột tháng để nhóm
    df["OrderMonth"] = df["OrderDate"].dt.to_period("M").dt.to_timestamp()

    # Có thể bỏ các dòng không có thông tin cần thiết
    df = df.dropna(subset=["OrderID", "OrderMonth"])

    return df


def compute_monthly_cancellation_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính tỷ lệ huỷ đơn theo tháng:
    - Orders: tổng số đơn
    - CancelledOrders: số đơn bị huỷ
    - CancellationRate: CancelledOrders / Orders
    - MonthIndex: số thứ tự tháng (0,1,2,...) dùng cho mô hình hồi quy
    """
    monthly = (
        df.groupby("OrderMonth")
          .agg(
              Orders=("OrderID", "nunique"),
              CancelledOrders=("Cancelled", "sum"),
          )
          .reset_index()
    )

    monthly["CancellationRate"] = monthly["CancelledOrders"] / monthly["Orders"]
    monthly = monthly.sort_values("OrderMonth").reset_index(drop=True)
    monthly["MonthIndex"] = np.arange(len(monthly))

    return monthly

if __name__ == "__main__":
    from pathlib import Path

    data_path = Path("data/orders.csv")        # đường dẫn tính từ thư mục gốc project
    df = load_and_preprocess_orders(data_path)
    monthly_df = compute_monthly_cancellation_rate(df)

    print("👉 5 dòng đầu sau khi xử lý:")
    print(monthly_df.head())

    # Lưu thử ra để kiểm tra
    out_path = Path("output/data/monthly_debug.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    monthly_df.to_csv(out_path, index=False)
    print("✅ Đã lưu:", out_path)
