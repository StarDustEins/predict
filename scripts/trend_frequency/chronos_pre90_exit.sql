-- One sell attempt after bid reaches 0.90. No proceeds assumed on unfilled shares.
-- Run from data/research/trend_frequency after chronos_pre90.py.
set threads=6;
create temp table entries as
select f.*, w.cid, if(f.iv=15,.05,.01) fee,
       if(f.up,f.ub90,f.db90) first_bid90
from (select * from 'chronos3/archive/calibration/pre90_fills*.csv'
      union all by name select * from 'chronos3/archive/calibration/pre90_prior_fills*.csv') f join 'windows.csv' w using(iv,ws);
create temp table b as
select condition_id cid,t_rel::int t,up_bid ub,dn_bid db,up_bid_sz uq,dn_bid_sz dq,
       ts_ms-last_book_change_ms age
from '../historical_tape_90d/tape/dt=*.parquet'
where symbol='BTC' and interval_mins in (15,60) and t_rel<interval_mins*60;
-- A bid observed before the order response is unavailable for an exit.
-- Allow two seconds after entry for position availability, then observe fresh bids.
create temp table exits as
select e.iv,e.ws,e.rule,min(b.t) trigger_t
from entries e join b on e.cid=b.cid and b.t>=e.arrival+2
where b.age between 0 and 5000 and if(e.up,b.ub,b.db)>=.90 and if(e.up,b.uq,b.dq)>0
group by e.iv,e.ws,e.rule;
create temp table sold as
with x as (select e.*,k.lag_s,a.trigger_t,if(e.up,b.ub,b.db) sell_px,if(e.up,b.uq,b.dq) size_bid,
              b.age quote_age
from entries e cross join (values (1),(2),(5)) k(lag_s)
left join exits a using(iv,ws,rule)
left join b on b.cid=e.cid and b.t=a.trigger_t+k.lag_s),
y as (select *,if(sell_px>=.90 and size_bid>0 and quote_age between 0 and 5000,
                    least(qty,size_bid),0) sold_qty from x)
select *,coalesce(sold_qty*sell_px*(1-fee*(1-sell_px)),0)+(qty-sold_qty)*win::int-cost exit_pnl from y;
select if((select count(*) from sold)<>3*(select count(*) from entries),error('row mismatch'),0) invalid;
copy (select iv,rule,lag_s,count(*) n,count(trigger_t) triggered,countif(sold_qty>0) sold_count,
       sum(pnl) hold_pnl,sum(exit_pnl) exit_pnl,100*sum(exit_pnl)/sum(cost) exit_roi,
       100*avg((exit_pnl>0)::int) profitable_pct
from sold group by all order by iv,rule,lag_s)
to 'chronos3/archive/calibration/pre90_exit.csv' (header);
select iv,rule,n,triggered,sold_count,round(hold_pnl,2),round(exit_pnl,2),round(exit_roi,2)
from 'chronos3/archive/calibration/pre90_exit.csv' where lag_s=2;
