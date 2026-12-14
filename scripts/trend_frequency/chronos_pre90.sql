-- Run from data/research/trend_frequency. Keep the prior matched TWAP universe.
set threads=6;
create temp table w as
select iv,ws,cid,won from 'chronos3/archive/ledger15.csv' where eligible and twap
union all select iv,ws,cid,won from 'chronos3/archive/ledger60.csv' where eligible and twap;
create temp table book as
select iv, ws, t_rel::int t, btc_mid spot, up_ask ua,dn_ask da,up_bid ub,dn_bid db,
       up_ask_sz uq,dn_ask_sz dq,ts_ms-last_book_change_ms age
from '../historical_tape_90d/tape/dt=*.parquet' b join w on b.condition_id=w.cid
where b.t_rel>=0 and b.t_rel<iv*60;
select if(count(*)>0,error('irregular clock'),0) as invalid
from (select iv,ws from book group by all having count(*)<>60*iv or count(distinct t)<>60*iv);
create temp table touches as
select iv,ws,
 min(t) filter(where greatest(ua,ub)>=.90) u90,min(t) filter(where greatest(da,db)>=.90) d90,
 min(t) filter(where ub>=.90) ub90,min(t) filter(where db>=.90) db90,
 min(t) filter(where ub>=.95) ub95,min(t) filter(where db>=.95) db95,
 min(t) filter(where ub>=.99) ub99,min(t) filter(where db>=.99) db99,
 least(u90,d90) first90
from book group by iv,ws;
copy (select * from w join touches using(iv,ws) order by iv,ws)
to 'chronos3/archive/calibration/pre90_clocks.csv' (header);
-- For evaluation, keep fixed-token delayed offers. No delayed price enters a decision.
create temp table snapshots as
select iv,ws,t,age,ua,da,ub,db,uq,dq,
 lag(spot) over seq btc,lag(spot,31) over seq prior_btc,lag(ua,30) over seq ua30,lag(da,30) over seq da30,
 lead(ua,1) over seq ua1,lead(da,1) over seq da1,lead(uq,1) over seq uq1,lead(dq,1) over seq dq1,
 lead(ua,2) over seq ua2,lead(da,2) over seq da2,lead(uq,2) over seq uq2,lead(dq,2) over seq dq2,
 lead(ua,5) over seq ua5,lead(da,5) over seq da5,lead(uq,5) over seq uq5,lead(dq,5) over seq dq5
from book window seq as (partition by iv,ws order by t);
create temp table anchors as
select (ts_ms//60000+1)*60 ws,avg(btc_mid) strike from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%15=14 group by all having count(btc_mid)=60;
create temp table f as
with x as (select b.*,ua>da as up, if(up,ua,da) ask,if(up,ub,db) bid,if(up,uq,dq) depth,
     if(up,ua30,da30) prev,ws+((t-2)//60)*60 as clock
from snapshots b join touches using(iv,ws)
where t between 60 and iv*60-90 and (first90 is null or t<first90)
  and age between 0 and 5000 and ua+da between 0.999999 and 1.030001)
select iv,ws,t,clock,up,ask,bid,prev,1e4*ln(btc/strike) distance,1e4*ln(btc/prior_btc) r30,
 i.spot_rv_60m_bps rv,i.dvol_1m_bps dv,
 if(up,ua1,da1) a1,if(up,uq1,dq1) q1,if(up,ua2,da2) a2,if(up,uq2,dq2) q2,
 if(up,ua5,da5) a5,if(up,uq5,dq5) q5
from x join anchors using(ws) left join '../historical_tape_90d/intel.parquet' i
on i.ts_ms=clock*1000 and i.symbol='BTC'
where ask between 0.70 and 0.89 and depth>=5 and bid>0 and ask-bid between 0.00001 and 0.030001;
copy (select * from f order by iv,ws,t) to 'chronos3/archive/calibration/pre90_tape.parquet' (format parquet,compression zstd);
select iv,count(*),count(distinct ws),count(distance),count(rv) from f group by iv;
copy (select iv,iv*60-t remaining,count(*) n,
100*avg(((coalesce(ub,0)>coalesce(db,0))=won)::int) leader_win,
100*avg((greatest(ub,db)>=0.99)::int) bid99
from book join w using(iv,ws)
where iv*60-t in (300,120,60,30,10,5) and coalesce(ub,0)<>coalesce(db,0)
group by all order by iv,remaining desc)
to 'chronos3/archive/calibration/pre90_decay.csv' (header);
