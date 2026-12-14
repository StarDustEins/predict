-- Run inside data/research/trend_v1. Each decision is 30s past a minute boundary.
-- Use exact timestamps. Missing observations stay missing.
create temp table universe as
select window_start_sec ws, 60 iv, condition_id cid, official_winner='Up' won,
       slug like 'btc-updown-1h-%' as twap
from '../historical_tape_90d/catalog.parquet' where interval_mins=60 and symbol='BTC'
  and official_winner in ('Up','Down')
qualify row_number() over(partition by ws order by twap desc, cid)=1
union all select ws, 240, cid, won=1, true from 'four_catalog.csv';
create temp table clocks as
select *,ws+t as stamp from universe, lateral range(iv*30,iv*60-if(iv=60,120,180),60) r(t);
create temp table opening as
select (ts_ms//60000+1)*60 ws,avg(btc_mid) average_px,arg_max(btc_mid,ts_ms) last_px
from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%60=59 group by all having count(btc_mid)=60;
create temp table oi as
select epoch(create_time)::bigint as stamp, sum_open_interest::double oi
from 'metrics/*.csv' where symbol='BTCUSDT' and sum_open_interest>0;
create temp table state as
select ts_ms//1000 as stamp, spot_close, perp_close, spot_ofi_5m,perp_ofi_5m,
       spot_ofi_15m,perp_ofi_15m,spot_rv_60m_bps, dvol_1m_bps,btc_ret_5m_bps,
       lag(spot_close,15) over(order by ts_ms) lag15,
       lag(perp_close,5) over(order by ts_ms) perp_lag5
from '../historical_tape_90d/intel.parquet' where symbol='BTC';
create temp table metrics as
select c.*,s.* exclude(stamp),
       if(twap,average_px,last_px) as anchor,
       10000*ln(s.spot_close/anchor) as distance,
       10000*ln(s.spot_close/s.lag15) as ret15,
       10000*ln(s.perp_close/s.perp_lag5) as perp5,
       10000*ln(o.oi/o15.oi) as oi15,
       10000*ln(o.oi/o5.oi) as oi5,
       10000*ln(f.spot_close/s.spot_close) as future5
from clocks c join opening using(ws) join state s on s.stamp=c.stamp
left join oi o on o.stamp=(c.stamp//300)*300-300
left join oi o15 on o15.stamp=(c.stamp//300)*300-1200
left join oi o5 on o5.stamp=(c.stamp//300)*300-600
left join state f on f.stamp=c.stamp+300;
create temp table snap as
select a.condition_id cid,a.t_rel::int sec,up_bid,up_ask,dn_bid,dn_ask,up_ask_sz,dn_ask_sz,
       ts_ms-last_book_change_ms as age
from '../historical_tape_90d/tape/dt=*.parquet' a
where interval_mins=60 and t_rel>=1800 and t_rel::int%60 in (30,31,32,35);
copy (
select m.*,a.up_ask ua,a.up_bid ub,a.dn_ask da,a.dn_bid db,a.age,
       a.up_ask_sz uq,a.dn_ask_sz dq,
       b.up_ask ua1,b.dn_ask da1,b.up_ask_sz uq1,b.dn_ask_sz dq1,
       d.up_ask ua2,d.dn_ask da2,d.up_ask_sz uq2,d.dn_ask_sz dq2,
       e.up_ask ua5,e.dn_ask da5,e.up_ask_sz uq5,e.dn_ask_sz dq5
from metrics m
left join snap a on a.cid=m.cid and a.sec=m.t+30
left join snap b on b.cid=m.cid and b.sec=m.t+31
left join snap d on d.cid=m.cid and d.sec=m.t+32
left join snap e on e.cid=m.cid and e.sec=m.t+35
order by iv,ws,t
) to 'features.csv' (header);
