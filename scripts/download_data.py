"""Download the official UCI Online Retail dataset (ID 352) and export CSV files."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path = RAW_DIR / "Online_Retail.xlsx"
    csv_path = RAW_DIR / "online_retail.csv"
    nov_path = RAW_DIR / "online_retail_nov2011.csv"

    if not xlsx_path.exists():
        print(f"Downloading UCI Online Retail dataset from {UCI_URL} ...")
        resp = requests.get(UCI_URL, timeout=120)
        resp.raise_for_status()
        xlsx_path.write_bytes(resp.content)
        print(f"Saved {xlsx_path} ({xlsx_path.stat().st_size:,} bytes)")

    df = pd.read_excel(xlsx_path)
    df.to_csv(csv_path, index=False)
    print(f"Saved full CSV: {csv_path} ({df.shape})")

    dt = pd.to_datetime(df["InvoiceDate"])
    nov = df[(dt >= "2011-11-01") & (dt < "2011-12-01")]
    nov.to_csv(nov_path, index=False)
    print(f"Saved November 2011 slice: {nov_path} ({nov.shape})")


if __name__ == "__main__":
    main()
