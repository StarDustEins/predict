CREATE TEMP TABLE r AS SELECT regexp_extract(filename, '([^/]+).csv$',1) as ds,* exclude(filename)
FROM read_csv_auto(['all.csv','venue_all.csv','results.csv','venue.csv','broad.csv'],filename=true);
SELECT ds,count(distinct ws),count(distinct ws//86400) FROM r group by 1;
CREATE TEMP TABLE pairs AS
SELECT x.*,b.filled as bf,b.pnl as bp,b.tries bt,x.pnl-b.pnl as diff
FROM r x JOIN r b USING(ds,strategy,ws,delay,reply)
WHERE b.policy=if(ends_with(x.policy,'_qty'),'base_qty','base');
CREATE TEMP TABLE stats AS
SELECT ds,strategy,delay,reply,policy,count(*) n, count(filled) fills,sum(tries) tries,
countif(filled=winner) wins,round(sum(cost),2) as cost,round(sum(pnl),2) net,
round(sum(diff),2) delta,countif(diff>1e-7) better,countif(diff< -1e-7) worse,
countif(bf!=first_side and bf=winner) rev_win,countif(bf!=first_side and bf!=winner) rev_loss
FROM pairs group by all order by ds,strategy,delay,reply,policy;
COPY stats TO 'summary.csv' (HEADER);
COPY (SELECT ds,strategy,ws//86400 as day,delay,reply,policy,sum(diff) delta FROM pairs group by all)
TO 'daily.csv' (HEADER);
SELECT * FROM stats WHERE ds in ('all','venue_all') and delay=400 and reply=900 and not ends_with(policy,'_qty');
SELECT ds,strategy,delay,reply,round(max(net) filter(policy='base'),2) as base,
max(delta) filter(policy='lock') as lock_delta,max(delta) filter(policy='once') as once_delta,
max(delta) filter(policy='extra') as extra_delta,max(delta) filter(policy='both') as both_delta
FROM stats WHERE ds in ('all','venue_all') group by all order by 1,2,3,4;
-- Compare the two clocks on the same windows. Both use the receipt-time signal.
SELECT strategy,policy,count(*) n,count(a.filled) fills,sum(a.tries) attempts,
       round(sum(a.pnl),2) receipt_net,round(sum(v.pnl),2) venue_net
FROM r a JOIN r v USING(strategy,ws,policy,delay,reply)
WHERE a.ds='all' AND v.ds='venue_all' AND delay=400 AND reply=900
  AND policy IN ('base','lock','once','extra','both')
GROUP BY ALL ORDER BY 1,2;
