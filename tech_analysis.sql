-- =====================================================================
-- Tech-stock analysis: headline sentiment vs returns, by day / week / month
--   Discovery period: before 2016-01-01
--   Holdout period:   2016-01-01 onward
--
-- Run AFTER prelim_analysis1.sql (uses sentiment_headlines and daily_returns):
--   docker exec -i csci5707-db psql -U postgres -d csci5707 < tech_analysis.sql
-- Then:
--   python tech_analysis.py
--
-- Builds:  tech_tickers        which stocks count as tech (edit the list here)
--          tech_headlines      one row per headline, mapped to a trading day
--          tech_period_returns returns per ticker per day / week / month
--          tech_panel          sentiment joined to returns (what Python reads)
-- =====================================================================
\set ON_ERROR_STOP on

-- ---------------------------------------------------------------------
-- 1. Tech universe
--    Chosen by company type, before looking at any results.
--    Left out on purpose, because the ticker now belongs to another company
--    and Yahoo returns the NEW company's prices for the OLD company's news:
--      P    headlines = Pandora Media,  prices = a company listed Oct 2015
--      COHR headlines = Coherent Inc.,  prices = II-VI (took the ticker later)
--    MSFT is missing because the Kaggle file has no MSFT headlines.
--    GOOG is left out because GOOGL is the same company.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS tech_tickers CASCADE;
CREATE TABLE tech_tickers (ticker TEXT PRIMARY KEY, subsector TEXT NOT NULL);

INSERT INTO tech_tickers
SELECT unnest(string_to_array(list, ' ')), subsector
FROM (VALUES
  ('Semiconductors', 'NVDA AMD INTC QCOM TXN AVGO MU AMAT LRCX KLAC ASML TSM ADI MCHP NXPI MRVL MPWR ENPH FSLR'),
  ('Software',       'ORCL CRM ADBE INTU ADSK NOW WDAY PANW FTNT CHKP CDNS SNPS TYL PAYC FICO PTC HUBS RNG AKAM VRSN'),
  ('Hardware',       'AAPL CSCO HPQ STX WDC NTAP ANET MSI NOK ERIC GRMN LOGI ZBRA TRMB XRX TDC TEL KEYS APH CDW IPGP'),
  ('IT services',    'IBM ACN CTSH INFY WIT EPAM IT BR LDOS ADP PAYX V MA FIS FISV GPN'),
  ('Internet',       'GOOGL AMZN NFLX EBAY BIDU BABA JD GRPN YELP')
) AS v(subsector, list);

-- ---------------------------------------------------------------------
-- 2. Headline -> trading day (same rule as prelim_analysis1.sql)
--    * New York time; at/after 4:00 pm ET counts toward the next day
--    * weekends/holidays roll forward to the next trading day
--    * new here: a headline may roll at most 7 days, so news from before a
--      company's first price is dropped instead of piling onto its first day
--
--    is_recap marks headlines that just describe a price move ("52-Week
--    Highs", "Biggest Movers", "shares down 5%"). These match same-day
--    returns by construction, so we also measure sentiment without them.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS tech_headlines CASCADE;
CREATE TABLE tech_headlines AS
WITH h AS (
    SELECT s.stock AS ticker, s.title, s.sentiment_score,
           (s.date AT TIME ZONE 'America/New_York')::date
             + CASE WHEN (s.date AT TIME ZONE 'America/New_York')::time >= TIME '16:00'
                    THEN 1 ELSE 0 END AS cal_day
    FROM sentiment_headlines s
    JOIN tech_tickers t ON t.ticker = s.stock
)
SELECT h.ticker, td.day, h.title, h.sentiment_score,
       h.title ~* ('(52.?week|all.?time (high|low)|new (high|low)s?\y|movers|stocks? moving|gainers|losers'
                || '|(pre|after|mid).?(market|hours|day)|premarket|volume|technical|option|bullish|bearish'
                || '|\y(shares?|stocks?) .*(higher|lower|up|down|rise|rising|fall|falling|gain|drop|jump|trading|moving)'
                || '|\y(up|down|higher|lower|gains?|falls?|drops?|jumps?|rises?) .*[0-9.]+ ?%'
                || '|rall(y|ies|ying)|surg(e|es|ing)|plung(e|es|ing)|spik(e|es|ing)|tumbl(e|es|ing)'
                || '|soar(s|ing)?\y|slump|sell.?off|sink(s|ing)?\y|slid(e|es|ing)\y)') AS is_recap
FROM h
JOIN LATERAL (
    SELECT r.day FROM daily_returns r
    WHERE r.ticker = h.ticker AND r.day >= h.cal_day AND r.day <= h.cal_day + 7
    ORDER BY r.day LIMIT 1
) td ON TRUE;
CREATE INDEX ON tech_headlines (ticker, day);

-- ---------------------------------------------------------------------
-- 3. Returns per ticker for each day, week and month
--    ret      = last close of this period  vs last close of the previous one
--    next_ret = next trading day's close vs today's close (daily rows only)
--    xret / next_xret = the same minus XLK (tech-sector ETF), i.e. how the
--               stock did compared with the tech sector as a whole
--    * Weeks start Monday. All trading days count, not only days with news.
--    * The data stops on Tue 2020-06-09, so that week and June 2020 are
--      incomplete and are dropped.
--    * next_ret is blank where it would cross from discovery into holdout.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS tech_period_returns CASCADE;
CREATE TABLE tech_period_returns AS
WITH closes AS (
    SELECT f.freq, r.ticker, date_trunc(f.unit, r.day)::date AS period_start,
           (array_agg(r.close ORDER BY r.day DESC))[1] AS close
    FROM daily_returns r
    CROSS JOIN (VALUES ('daily','day'), ('weekly','week'), ('monthly','month')) AS f(freq, unit)
    WHERE r.ticker = 'XLK' OR r.ticker IN (SELECT ticker FROM tech_tickers)
    GROUP BY 1, 2, 3
), complete AS (
    SELECT * FROM closes
    WHERE NOT (freq = 'weekly'  AND period_start >= DATE '2020-06-08')
      AND NOT (freq = 'monthly' AND period_start >= DATE '2020-06-01')
), rets AS (
    SELECT freq, ticker, period_start,
           close / LAG(close) OVER w - 1 AS ret,
           CASE WHEN freq = 'daily'
                 AND (period_start < DATE '2016-01-01')
                   = (LEAD(period_start) OVER w < DATE '2016-01-01')
                THEN LEAD(close) OVER w / close - 1 END AS next_ret
    FROM complete
    WINDOW w AS (PARTITION BY freq, ticker ORDER BY period_start)
)
SELECT r.freq, r.ticker, r.period_start, r.ret, r.next_ret,
       r.ret      - m.ret      AS xret,
       r.next_ret - m.next_ret AS next_xret
FROM rets r
JOIN rets m ON m.ticker = 'XLK' AND m.freq = r.freq AND m.period_start = r.period_start
WHERE r.ticker <> 'XLK';
ALTER TABLE tech_period_returns ADD PRIMARY KEY (freq, ticker, period_start);

-- ---------------------------------------------------------------------
-- 4. Analysis panel: one row per ticker per period that had news
--    sentiment      = average score of all headlines in the period
--    sentiment_news = the same without price-recap headlines
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS tech_panel;
CREATE TABLE tech_panel AS
WITH sent AS (
    SELECT f.freq, h.ticker, date_trunc(f.unit, h.day)::date AS period_start,
           AVG(h.sentiment_score)                               AS sentiment,
           AVG(h.sentiment_score) FILTER (WHERE NOT h.is_recap) AS sentiment_news,
           COUNT(*)                                             AS n_headlines
    FROM tech_headlines h
    CROSS JOIN (VALUES ('daily','day'), ('weekly','week'), ('monthly','month')) AS f(freq, unit)
    GROUP BY 1, 2, 3
)
SELECT s.freq, s.ticker, t.subsector, s.period_start,
       CASE WHEN s.period_start < DATE '2016-01-01' THEN 'pre-2016' ELSE 'post-2016' END AS period,
       s.sentiment, s.sentiment_news, s.n_headlines,
       r.ret, r.next_ret, r.xret, r.next_xret
FROM sent s
JOIN tech_tickers t        USING (ticker)
JOIN tech_period_returns r USING (freq, ticker, period_start)
WHERE r.ret IS NOT NULL;
ALTER TABLE tech_panel ADD PRIMARY KEY (freq, ticker, period_start);
ANALYZE tech_panel;

-- =====================================================================
-- Summary tables
-- =====================================================================
\pset footer off

\echo '\n== A. Tech coverage by period =='
SELECT freq, period, COUNT(DISTINCT ticker) AS tickers, COUNT(*) AS observations,
       SUM(n_headlines) AS headlines, MIN(period_start) AS first, MAX(period_start) AS last
FROM tech_panel GROUP BY 1, 2
ORDER BY array_position(ARRAY['daily','weekly','monthly'], freq), period DESC;

\echo '\n== B. Share of tech headlines that only describe a price move =='
SELECT CASE WHEN day < DATE '2016-01-01' THEN 'pre-2016' ELSE 'post-2016' END AS period,
       COUNT(*) AS headlines, ROUND(100.0 * AVG(is_recap::int), 1) AS pct_recap
FROM tech_headlines GROUP BY 1 ORDER BY 1 DESC;

\echo '\n== C. Pearson correlation of sentiment with returns =='
SELECT freq, period,
       ROUND(corr(sentiment, ret)::numeric,       4) AS same_period,
       ROUND(corr(sentiment, next_ret)::numeric,  4) AS next_day,
       ROUND(corr(sentiment, xret)::numeric,      4) AS same_vs_xlk,
       ROUND(corr(sentiment, next_xret)::numeric, 4) AS next_day_vs_xlk
FROM tech_panel GROUP BY 1, 2
ORDER BY array_position(ARRAY['daily','weekly','monthly'], freq), period DESC;

\echo '\n== D. Tech tickers with no pre-2016 news (they only appear in the holdout) =='
SELECT string_agg(ticker, ', ' ORDER BY ticker) AS holdout_only
FROM tech_tickers t
WHERE NOT EXISTS (SELECT 1 FROM tech_panel p WHERE p.ticker = t.ticker AND p.period = 'pre-2016');