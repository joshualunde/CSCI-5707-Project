-- Creates the tables and loads the data.
-- Docker runs this automatically on first start (working_dir / makes data/... = /data/...).
-- Without Docker: run  psql csci5707 -f load.sql  from the repo folder.

DROP TABLE IF EXISTS sentiment_headlines;
DROP TABLE IF EXISTS tickers;

CREATE TABLE sentiment_headlines (
    title           TEXT,
    date            TIMESTAMPTZ,
    stock           TEXT,
    sentiment       TEXT,
    positive        DOUBLE PRECISION,
    negative        DOUBLE PRECISION,
    neutral         DOUBLE PRECISION,
    sentiment_score DOUBLE PRECISION
);

CREATE TABLE tickers (
    date    DATE,
    ticker  TEXT,
    open    DOUBLE PRECISION,
    high    DOUBLE PRECISION,
    low     DOUBLE PRECISION,
    close   DOUBLE PRECISION,
    volume  DOUBLE PRECISION,
    PRIMARY KEY (ticker, date)
);

-- The \copy lines: each must stay on ONE line
\echo 'Loading headline sentiment...'
-- 1. Staging table: all TEXT, so malformed rows can't stop the load
CREATE TABLE staging_headlines (
    title TEXT, date TEXT, stock TEXT, sentiment TEXT,
    positive TEXT, negative TEXT, neutral TEXT, sentiment_score TEXT
);
\copy staging_headlines FROM PROGRAM 'gunzip -c data/headline_sentiment.csv.gz' WITH (FORMAT csv, HEADER true)

-- 2. Copy only rows whose values convert cleanly
INSERT INTO sentiment_headlines
SELECT title,
       date::timestamptz,
       stock,
       sentiment,
       positive::double precision,
       negative::double precision,
       neutral::double precision,
       sentiment_score::double precision
FROM staging_headlines
WHERE pg_input_is_valid(date,            'timestamptz')
  AND pg_input_is_valid(positive,        'double precision')
  AND pg_input_is_valid(negative,        'double precision')
  AND pg_input_is_valid(neutral,         'double precision')
  AND pg_input_is_valid(sentiment_score, 'double precision');

-- 3. Report how many rows were skipped, then drop staging
SELECT (SELECT COUNT(*) FROM staging_headlines)
     - (SELECT COUNT(*) FROM sentiment_headlines) AS skipped_bad_rows;
DROP TABLE staging_headlines;

\echo 'Loading ticker prices...'
\copy tickers FROM PROGRAM 'gunzip -c data/ticker.csv.gz' WITH (FORMAT csv, HEADER true)

CREATE INDEX ON sentiment_headlines (stock, date);
ANALYZE;

SELECT 'sentiment_headlines' AS table_name, COUNT(*) AS row_count FROM sentiment_headlines
UNION ALL
SELECT 'tickers', COUNT(*) FROM tickers;