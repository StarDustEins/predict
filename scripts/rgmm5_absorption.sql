-- Run with duckdb -bail -list from the repo root. Use receipt time for all features.
SET threads=4;
CREATE TEMP TABLE signals AS
SELECT *, round((300-tau)*10)::BIGINT AS tick,
       CASE WHEN start < 1793500000 THEN 'Oct'
            WHEN start < 1796000000 THEN 'Nov' ELSE 'Dec' END AS cohort
FROM read_csv(['data/research/rgmm5_paper/turn_all.csv',
               'data/research/rgmm5_paper/turn_november.csv'])
WHERE qty>0;

-- Column 5 is (asset_id = up)::INT from almach_prints.py.
-- A Down BUY and an Up SELL both put pressure on the Up bid.
CREATE TEMP TABLE trades AS
SELECT column0 AS start, (column1+column2)//100 AS bucket,
       (column5=1)=(column6='BUY') AS buy_up,
       round(10000*if(column5=1,column7,1-column7))::INT AS up_px,
       sum(column8) AS shares
FROM read_csv('data/research/*/prints.csv.gz',header=false)
SEMI JOIN signals s ON column0=s.start AND (column1+column2)//100 BETWEEN s.tick-100 AND s.tick-1
WHERE column6 IN ('BUY','SELL') AND column2>=0 AND column8>0
GROUP BY ALL;

CREATE TEMP TABLE l1 AS
SELECT s.start,s.name,s.delay,s.tick,s.side,column0-s.start*10 AS bucket,
       if(s.side='Up',column2,10000-column3) AS bid,
       if(s.side='Up',column4,column5) AS bq
FROM read_csv(['data/research/almach_oct/*.l1.gz','data/research/almach_books/*.l1.gz','data/research/almach_check/*.l1.gz','data/research/almach_reserve/*.l1.gz','data/research/profit_check_1212/*.l1.gz','data/research/btc5_dec11/*.l1.gz','data/research/btc5_prior/*.l1.gz','data/research/btc5_ab6_holdout/*.l1.gz','data/research/btc5_late_holdout/*.l1.gz'], header=false)
JOIN signals s ON column0//3000*300=s.start
WHERE column0-s.start*10 BETWEEN s.tick-100 AND s.tick+100
AND column0*100-column1 BETWEEN 0 AND 1500 AND 0<column2 AND column2<column3 AND column3<10000;

-- Match aggressive prints at the pre-print best bid. Require observed depletion
-- 100ms later and replenishment at the same price within the next second.
CREATE TEMP TABLE impact AS
WITH hits AS (
 SELECT a.start,a.name,a.delay,a.tick,a.bucket,a.bid,a.bq,
        sum(if(t.buy_up=(a.side='Up'),t.shares,-t.shares)) AS signed_qty,
        sum(if(t.buy_up<>(a.side='Up') AND
               if(a.side='Up',t.up_px,10000-t.up_px)=a.bid,t.shares,0)) AS hit
 FROM l1 a JOIN trades t USING(start,bucket)
 WHERE a.bucket<a.tick
 GROUP BY ALL
), obs AS (
 SELECT h.*,b.bq AS after_qty,b.bid AS after_bid,
        c.bq AS restored_qty,c.bid AS restored_bid
 FROM hits h
 LEFT JOIN l1 b ON b.start=h.start AND b.name=h.name AND b.delay=h.delay AND b.bucket=h.bucket+1
 LEFT JOIN l1 c ON c.start=h.start AND c.name=h.name AND c.delay=h.delay AND c.bucket=h.bucket+10
 AND h.bucket+10<=h.tick
)
SELECT start,name,delay,sum(signed_qty) AS flow,
 count(distinct (tick-bucket-1)//10) filter(signed_qty<0) AS pressure_seconds,
 countif(hit>0 AND after_bid=bid AND after_qty<bq AND after_qty>0
         AND restored_bid=bid AND restored_qty>=bq) AS replenished
FROM obs GROUP BY ALL;

CREATE TEMP TABLE result AS
WITH prices AS (
 SELECT start,name,delay,max(bid) filter(bucket=tick-100) AS before_bid,
 max(bid) filter(bucket=tick) AS last_bid,max(bid) filter(bucket=tick+100) AS later_bid
 FROM l1 GROUP BY ALL
)
SELECT s.*,flow,pressure_seconds,replenished,last_bid>=before_bid AS held,
 (later_bid-last_bid)/100 AS forward_bid_cents,
 CASE WHEN flow IS NULL OR before_bid IS NULL OR last_bid IS NULL THEN 'missing'
      WHEN flow>=0 OR pressure_seconds<3 THEN 'other'
      WHEN last_bid<before_bid THEN 'lost'
      WHEN replenished>0 THEN 'refill' ELSE 'held' END AS observation
FROM signals s LEFT JOIN prices USING(start,name,delay)
LEFT JOIN impact USING(start,name,delay);
COPY (FROM result ORDER BY start,name,delay) TO 'data/research/edge_eval/absorption.csv' (HEADER);
SELECT name,delay,observation,count(*) n,countif(net>0) wins,round(sum(net),2) pnl,
 round(avg(forward_bid_cents),2) next_bid_cents,round(avg(signal_ask),3) ask
FROM result GROUP BY ALL ORDER BY 1,2,3;
