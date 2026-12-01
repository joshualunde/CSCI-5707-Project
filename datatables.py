import time
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
import yfinance as yf

START_DATE = '2009-02-12'
END_DATE = '2020-06-10'
INTERVAL = '1d'
BATCH_SIZE = 100
THREADS = 8
PAUSE = 2  #so yf doesn't limit batch pulls
MAX_RETRIES = 3
TICKER_OUTPUT_CSV = 'ticker.csv'
KAGGLE_OUTPUT_CSV = 'kaggle.csv'

'''
Import Kaggle data
'''
# Other kaggle filepaths
# raw_analyst_ratings.csv
# raw_partner_headlines.csv

file_path = "analyst_ratings_processed.csv"

# Load the latest version
kaggle_df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests",
  file_path
)

kaggle_df.to_csv(KAGGLE_OUTPUT_CSV, index = False)
print('Saved to: ', KAGGLE_OUTPUT_CSV)

tickers = (
    kaggle_df['stock']
    .dropna()            # drop NaN rows, which would otherwise be floats
    .astype(str)
    .str.strip()
    .str.upper()
    .unique()
    .tolist()            # change from ndarray to list for yf to work
)
# print(len(tickers))

'''
    Import yahoo finance ticker history for stocks in kaggle dataset
    commented out because data is in ticker.csv (code takes rlly long to run)
# '''
# def chunks(lst, n):
#     """Yield successive n-sized pieces of lst."""
#     for i in range(0, len(lst), n):
#         yield lst[i:i + n]


# def download_batch(batch):
#     """Download one batch, retrying with a growing wait if it fails."""
#     for attempt in range(1, MAX_RETRIES + 1):
#         try:
#             return yf.download(
#                 tickers=batch,
#                 start=START_DATE,
#                 end=END_DATE,
#                 interval=INTERVAL,
#                 group_by="ticker",   # columns become (Ticker, Open/High/Low/Close/Volume)
#                 auto_adjust=True,    # prices adjusted for splits and dividends
#                 progress=False,
#                 threads=THREADS,     # cap threads instead of one per ticker
#             )
#         except Exception as e:
#             wait = PAUSE * attempt * 5
#             print(f"  attempt {attempt} failed ({e}); retrying in {wait}s")
#             time.sleep(wait)
#     print("  giving up on this batch")
#     return None


# frames = []
# batches = list(chunks(tickers, BATCH_SIZE))
# for i, batch in enumerate(batches, start=1):
#     print(f"Batch {i}/{len(batches)}: {batch[0]} … {batch[-1]}")
#     df = download_batch(batch)
#     if df is not None and not df.empty:
#         frames.append(df)
#     time.sleep(PAUSE)

# if not frames:
#     raise SystemExit("No price data downloaded.")

# # Put all batches side by side (they share the same Date index)
# wide_df = pd.concat(frames, axis=1)

# # Drop tickers whose columns are entirely empty (delisted / not found)
# wide_df = wide_df.dropna(axis=1, how="all")

# stock_df = (
#     wide_df
#     .stack(level=0, future_stack=True)   # move Ticker from columns into the index
#     .rename_axis(["Date", "Ticker"])
#     .reset_index()
#     .dropna(subset=["Close"])            # remove days a ticker didn't trade
# )
# stock_df.columns.name = None

# print(stock_df.head())
# print("Price rows:", len(stock_df))
# print("Tickers with data:", stock_df["Ticker"].nunique(), "of", len(tickers))

# '''
# Save data
# '''
# stock_df.to_csv(OUTPUT_CSV, index=False)
# print("Saved to", OUTPUT_CSV)