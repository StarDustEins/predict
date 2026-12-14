-- Run in data/research/leader_discount. Keep every second including the final minute.
set threads=6;
create temp table anchors as
select (ts_ms//60000+1)*60 ws, avg(btc_mid) strike
from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%15=14 group by all having count(btc_mid)=60 and count(distinct ts_ms)=60;
create temp table raw as
select w.iv,w.ws,t_rel::int t,strike,btc_mid,
 ts_ms-last_book_change_ms age,
 up_bid ub,up_ask ua,up_bid_sz ubs,up_ask_sz uas,
 dn_bid db,dn_ask da,dn_bid_sz dbs,dn_ask_sz das
from '../historical_tape_90d/tape/dt=*.parquet' b
join 'windows.csv' w on b.condition_id=w.cid join anchors using(ws)
where t_rel>=0 and t_rel<w.iv*60;
select if(count(*)=0,'ok',error('irregular seconds')) grid
from (select iv,ws from raw group by all having count(*)<>max(t)-min(t)+1 or count(distinct t)<>count(*));
copy (select iv,ws,t,strike,lag(btc_mid) over(partition by iv,ws order by t) spot,
 age,ub,ua,ubs,uas,db,da,dbs,das from raw order by iv,ws,t) to 't60.csv.gz' (header,compression gzip);
