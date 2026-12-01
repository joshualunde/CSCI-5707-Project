import time
import os
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
import yfinance as yf
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

START_DATE = '2009-02-12'
END_DATE = '2020-06-10'
INTERVAL = '1d'
BATCH_SIZE = 100
MODEL_NAME = "ProsusAI/finbert"
BATCH = 64
MAX_LENGTH = 64
CHUNK_SIZE = 50_000
THREADS = 8
PAUSE = 2  #so yf doesn't limit batch pulls
MAX_RETRIES = 3
CHECKPOINT_DIR = "sentiment_parts"
SENTIMENT_OUTPUT_FILE = "headline_sentiment.csv.gz"
TEST_LIMIT = None  
TICKER_OUTPUT_CSV = 'ticker.csv.gz'
KAGGLE_OUTPUT_CSV = 'kaggle.csv.gz'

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

#Clean up data
kaggle_df = kaggle_df[["title", "date", "stock"]].dropna(subset=["title"])
kaggle_df["title"] = kaggle_df["title"].astype(str).str.strip()
if TEST_LIMIT:
    kaggle_df = kaggle_df.head(TEST_LIMIT)

# kaggle_df.to_csv(KAGGLE_OUTPUT_CSV, index = False)
# print('Saved to: ', KAGGLE_OUTPUT_CSV)

#For articles that appear for multiple tickers
unique_titles = kaggle_df["title"].drop_duplicates().tolist()
print(f"Rows: {len(kaggle_df):,}   unique headlines: {len(unique_titles):,}")

#for downloading ticker info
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
Finbert sentiment analysis
'''
# if torch.cuda.is_available():
#     device = "cuda"                # NVIDIA GPU
# elif torch.backends.mps.is_available():
#     device = "mps"                 # Apple Silicon GPU
# else:
#     device = "cpu"
# print("Using device:", device)

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
# model.eval()
# # FinBERT's label order, e.g. {0: 'positive', 1: 'negative', 2: 'neutral'}
# labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]


# def score_batch(texts):
#     """Return class probabilities (one row per headline) for a list of headlines."""
#     enc = tokenizer(texts, padding=True, truncation=True,
#                     max_length=MAX_LENGTH, return_tensors="pt").to(device)
#     with torch.no_grad():
#         logits = model(**enc).logits
#     return torch.softmax(logits, dim=-1).cpu().numpy()

# ##RUn in chunks in case of crashing
# os.makedirs(CHECKPOINT_DIR, exist_ok=True)
# n_chunks = (len(unique_titles) + CHUNK_SIZE - 1) // CHUNK_SIZE

# for c in range(n_chunks):
#     part_path = os.path.join(CHECKPOINT_DIR, f"part_{c:04d}.csv.gz")
#     if os.path.exists(part_path):
#         print(f"Chunk {c + 1}/{n_chunks} already done, skipping")
#         continue

#     chunk = unique_titles[c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
#     rows = []
#     for i in tqdm(range(0, len(chunk), BATCH), desc=f"Chunk {c + 1}/{n_chunks}"):
#         batch = chunk[i:i + BATCH]
#         rows.extend(score_batch(batch))

#     part = pd.DataFrame(rows, columns=labels)
#     part.insert(0, "title", chunk)
#     part.to_csv(part_path, index=False)

# ##add chunks back in and join back to kaggle data set
# scores = pd.concat(
#     (pd.read_csv(os.path.join(CHECKPOINT_DIR, f)) for f in sorted(os.listdir(CHECKPOINT_DIR))),
#     ignore_index=True,
# ).drop_duplicates(subset="title")

# scores["sentiment"] = scores[labels].idxmax(axis=1)                 # most likely label
# scores["sentiment_score"] = scores["positive"] - scores["negative"]  # -1 (bad) .. +1 (good)

# result = kaggle_df.merge(scores, on="title", how="left")
# result = result[["title", "date", "stock", "sentiment",
#                  "positive", "negative", "neutral", "sentiment_score"]]

# result.to_csv(SENTIMENT_OUTPUT_FILE, index=False)
# print(result.head())
# print(result["sentiment"].value_counts())
# print("Saved to", SENTIMENT_OUTPUT_FILE)

'''
    Import yahoo finance ticker history for stocks in kaggle dataset
    commented out because data is in ticker.csv (code takes rlly long to run)
# '''
def chunks(lst, n):
    """Yield successive n-sized pieces of lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def download_batch(batch):
    """Download one batch, retrying with a growing wait if it fails."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return yf.download(
                tickers=batch,
                start=START_DATE,
                end=END_DATE,
                interval=INTERVAL,
                group_by="ticker",   # columns become (Ticker, Open/High/Low/Close/Volume)
                auto_adjust=True,    # prices adjusted for splits and dividends
                progress=False,
                threads=THREADS,     # cap threads instead of one per ticker
            )
        except Exception as e:
            wait = PAUSE * attempt * 5
            print(f"  attempt {attempt} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    print("  giving up on this batch")
    return None


frames = []
batches = list(chunks(tickers, BATCH_SIZE))
for i, batch in enumerate(batches, start=1):
    print(f"Batch {i}/{len(batches)}: {batch[0]} … {batch[-1]}")
    df = download_batch(batch)
    if df is not None and not df.empty:
        frames.append(df)
    time.sleep(PAUSE)

if not frames:
    raise SystemExit("No price data downloaded.")

# Put all batches side by side (they share the same Date index)
wide_df = pd.concat(frames, axis=1)

# Drop tickers whose columns are entirely empty (delisted / not found)
wide_df = wide_df.dropna(axis=1, how="all")

stock_df = (
    wide_df
    .stack(level=0, future_stack=True)   # move Ticker from columns into the index
    .rename_axis(["Date", "Ticker"])
    .reset_index()
    .dropna(subset=["Close"])            # remove days a ticker didn't trade
)
stock_df.columns.name = None

print(stock_df.head())
print("Price rows:", len(stock_df))
print("Tickers with data:", stock_df["Ticker"].nunique(), "of", len(tickers))

'''
Save data
'''
stock_df.to_csv(TICKER_OUTPUT_CSV, index=False)
print("Saved to", TICKER_OUTPUT_CSV)