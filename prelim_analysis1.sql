-- =====================================================================
-- Preliminary analysis: daily headline sentiment vs daily stock returns
--   Discovery period: before 2016-01-01 (preliminary results below)
--   Holdout period:   2016-01-01 onward (checked later)
--
--   docker exec -i csci5707-db psql -U postgres -d csci5707 < sql/01_prelim_analysis.sql
-- =====================================================================

-- ---------------------------------------------------------------------
--    Daily returns per ticker
--    ret       = close vs previous trading day     (same-day price change)
--    next_ret  = next day's close vs today's close (next-day price change)
--    next2_ret = the day after that                (does any effect last?)
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS daily_returns CASCADE;
CREATE TABLE daily_returns AS
SELECT ticker,
       date AS day,
       close,
       volume,
       close / NULLIF(LAG(close) OVER w, 0) - 1               AS ret,
       LEAD(close) OVER w / NULLIF(close, 0) - 1              AS next_ret,
       LEAD(close, 2) OVER w / NULLIF(LEAD(close) OVER w, 0) - 1 AS next2_ret
FROM tickers
WHERE close > 0
WINDOW w AS (PARTITION BY ticker ORDER BY date);
ALTER TABLE daily_returns ADD PRIMARY KEY (ticker, day);

DROP TABLE IF EXISTS trading_days CASCADE;
CREATE TABLE trading_days AS SELECT DISTINCT day FROM daily_returns;
ALTER TABLE trading_days ADD PRIMARY KEY (day);

-- ---------------------------------------------------------------------
--    Headline -> trading day it can affect
--    * New York time; at/after 4:00 pm ET counts toward the next day
--    * weekends/holidays roll forward to the next trading day
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS daily_sentiment CASCADE;
CREATE TABLE daily_sentiment AS
WITH by_calendar_day AS (
    SELECT stock AS ticker,
           CASE WHEN (date AT TIME ZONE 'America/New_York')::time >= TIME '16:00'
                THEN (date AT TIME ZONE 'America/New_York')::date + 1
                ELSE (date AT TIME ZONE 'America/New_York')::date
           END                                            AS cal_day,
           SUM(sentiment_score)                           AS sum_score,
           COUNT(*)                                       AS n,
           COUNT(*) FILTER (WHERE sentiment = 'positive') AS n_pos,
           COUNT(*) FILTER (WHERE sentiment = 'negative') AS n_neg
    FROM sentiment_headlines
    GROUP BY 1, 2
)
SELECT c.ticker,
       td.day,
       SUM(c.sum_score) / SUM(c.n)    AS avg_sentiment,
       SUM(c.n)                       AS n_headlines,
       SUM(c.n_pos)::float / SUM(c.n) AS pct_positive,
       SUM(c.n_neg)::float / SUM(c.n) AS pct_negative
FROM by_calendar_day c
JOIN LATERAL (
    SELECT r.day FROM daily_returns r
    WHERE r.ticker = c.ticker AND r.day >= c.cal_day
    ORDER BY r.day LIMIT 1
) td ON TRUE
GROUP BY c.ticker, td.day;
ALTER TABLE daily_sentiment ADD PRIMARY KEY (ticker, day);

-- ---------------------------------------------------------------------
--    Ticker-level analysis view (daily moves beyond +/-50% = data errors)
-- ---------------------------------------------------------------------
CREATE VIEW sentiment_returns AS
SELECT r.ticker, r.day, r.close, r.ret, r.next_ret, r.next2_ret,
       s.avg_sentiment, s.n_headlines, s.pct_positive, s.pct_negative,
       CASE WHEN r.day < DATE '2016-01-01' THEN 'pre-2016' ELSE 'post-2016' END AS period
FROM daily_returns   r
JOIN daily_sentiment s USING (ticker, day)
WHERE (r.ret       IS NULL OR ABS(r.ret)       < 0.5)
  AND (r.next_ret  IS NULL OR ABS(r.next_ret)  < 0.5)
  AND (r.next2_ret IS NULL OR ABS(r.next2_ret) < 0.5);

ANALYZE daily_returns;
ANALYZE daily_sentiment;

-- =====================================================================
-- Preliminary results: DISCOVERY PERIOD ONLY (pre-2016)
-- =====================================================================
\pset footer off

\echo '\n== A. Coverage by period (row counts only - fine to look at both) =='
SELECT period,
       COUNT(DISTINCT ticker) AS tickers,
       COUNT(*)               AS news_days,
       SUM(n_headlines)       AS all_headlines,
       MIN(day) AS first_day, MAX(day) AS last_day
FROM sentiment_returns
GROUP BY period
ORDER BY period DESC;

\echo '\n== B. Tickers with price data but no matching news days =='
SELECT DISTINCT t.ticker FROM tickers t
WHERE NOT EXISTS (SELECT 1 FROM sentiment_returns s WHERE s.ticker = t.ticker)
ORDER BY 1;

\echo '\n== C. Ticker level, pre-2016: Pearson correlation of sentiment with returns =='
SELECT COUNT(*) AS n,
       ROUND(corr(avg_sentiment, ret)::numeric,       4) AS same_day,
       ROUND(corr(avg_sentiment, next_ret)::numeric,  4) AS next_day,
       ROUND(corr(avg_sentiment, next2_ret)::numeric, 4) AS day_after_next
FROM sentiment_returns
WHERE period = 'pre-2016';

\echo '\n== D. Ticker level, pre-2016: average return (%) by sentiment quintile =='
SELECT quintile,
       COUNT(*) AS n,
       ROUND(AVG(avg_sentiment)::numeric, 3)    AS avg_sentiment,
       ROUND((AVG(ret)      * 100)::numeric, 3) AS same_day_ret_pct,
       ROUND((AVG(next_ret) * 100)::numeric, 3) AS next_day_ret_pct
FROM (SELECT *, NTILE(5) OVER (ORDER BY avg_sentiment) AS quintile
      FROM sentiment_returns WHERE period = 'pre-2016') q
GROUP BY quintile ORDER BY quintile;