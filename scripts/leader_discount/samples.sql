-- Run from data/research/leader_discount with DuckDB CLI.
set threads=6;
create temp table listings as
select window_start_sec ws, interval_mins iv, condition_id cid, official_winner='Up' won
from '../historical_tape_90d/catalog.parquet'
where symbol='BTC' and interval_mins in (15,60) and official_winner in ('Up','Down')
and slug like 'btc-updown-%'
qualify row_number() over(partition by iv,ws order by cid)=1;
copy (from listings order by iv,ws) to 'windows.csv' (header);
create temp table anchors as
select (ts_ms//60000+1)*60 ws,avg(btc_mid) strike
from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%15=14 group by all having count(btc_mid)=60 and count(distinct ts_ms)=60;

-- Only the prior completed minute's intel snapshot, even at the minute boundary.
create temp table risk as
select ts_ms//1000 stamp,spot_rv_60m_bps rv,dvol_1m_bps dv
from '../historical_tape_90d/intel.parquet' where symbol='BTC';

create temp table raw as
select w.ws,w.iv,t_rel::int t,ts_ms-last_book_change_ms age,btc_mid mid,strike,
up_ask ua,up_bid ub,dn_ask da,dn_bid db,up_ask_sz uq,dn_ask_sz dq
from '../historical_tape_90d/tape/dt=*.parquet' b join listings w on b.condition_id=w.cid
join anchors a on a.ws=w.ws
where t_rel between w.iv*20-if(w.iv=15,181,601) and w.iv*60-85;
-- A hole must never turn a future quote into a shorter simulated latency.
select if(count(*)=0,'ok',error('duplicate or discontinuous grid')) as grid
from (select ws,iv from raw group by all
      having count(*)<>count(distinct t) or count(*)<>max(t)-min(t)+1);

copy (
with changes as (
 select *,if(iv=15,180,600) lookback,
  1e4*ln(lag(mid) over seq / lag(mid,16) over seq) step_bp
 from raw window seq as (partition by iv,ws order by t)
), recent as (
 -- Same sub-minute phase gives non-overlapping 15s changes ending at t-1.
 select * exclude(step_bp),stddev_samp(step_bp) over steps * 2 recent_rv,
 count(step_bp) over steps nsteps
 from changes window steps as (partition by iv,ws,t%15 order by t
 rows between (lookback//15-1) preceding and current row)
), ticks as (
 select *,
 lag(mid) over seq spot,lag(mid,11) over seq old_mid,
 min(mid) over minute_path floor_px,max(mid) over minute_path ceiling_px,
 count(mid) over minute_path n60,
 min(mid) over trail lo,max(mid) over trail hi,count(mid) over trail n,
 lag(ua,10) over seq old_u, lag(da,10) over seq old_d,
 lead(ua) over seq u1,lead(da) over seq d1,lead(uq) over seq uq1,lead(dq) over seq dq1,
 lead(ua,2) over seq u2,lead(da,2) over seq d2,lead(uq,2) over seq uq2,lead(dq,2) over seq dq2,
 lead(ua,5) over seq u5,lead(da,5) over seq d5,lead(uq,5) over seq uq5,lead(dq,5) over seq dq5
 ,lag(mid,lookback+1) over seq initial_px,
 min(mid) over history local_low,max(mid) over history local_high,count(mid) over history samples
 from recent window seq as (partition by iv,ws order by t),
 history as (partition by iv,ws order by t rows between (lookback+1) preceding and 1 preceding),
 minute_path as (partition by iv,ws order by t rows between 61 preceding and 1 preceding),
 trail as (partition by iv,ws order by t rows between 31 preceding and 1 preceding)
), side as (
 select *,spot>strike up_side from ticks
 where t between iv*20 and iv*60-90 and n=31 and (lo>strike or hi<strike)
)
select ws,iv,t,age,rv,dv,up_side as up,abs(1e4*ln(spot/strike)) distance,
 if(up_side,1,-1)*1e4*ln(spot/old_mid) impulse,
 if(nsteps=lookback//15 and samples=lookback+1,recent_rv,NULL) recent_rv,
 if(up_side,1,-1)*1e4*ln(spot/initial_px) trend_bp,
 1e4*ln(if(up_side,local_high/spot,spot/local_low)) pullback_bp,
 if(n60=61,if(up_side,1e4*ln(floor_px/strike),1e4*ln(strike/ceiling_px)),NULL) held_bp,
 ua+da pair_ask,if(up_side,ua,da) ask,if(up_side,ub,db) bid,
 if(up_side,uq,dq) depth,if(up_side,old_u,old_d) old_ask,
 if(up_side,u1,d1) a1,if(up_side,uq1,dq1) q1,
 if(up_side,u2,d2) a2,if(up_side,uq2,dq2) q2,
 if(up_side,u5,d5) a5,if(up_side,uq5,dq5) q5
from side join risk on stamp=ws+(t//60-1)*60
where if(up_side,ua,da) between 0.60 and 0.94
order by iv,ws,t
) to 'ticks.parquet' (format parquet,compression zstd);
