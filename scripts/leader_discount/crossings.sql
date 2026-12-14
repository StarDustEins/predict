-- Evaluation only. Never load this file in the signal or order logic.
set threads=6;
copy (
with anchors as (
 select (ts_ms//60000+1)*60 ws,avg(btc_mid) strike
 from '../historical_tape_90d/spot_1s.parquet'
 where ts_ms//60000%15=14 group by all having count(btc_mid)=60 and count(distinct ts_ms)=60
), path as (
 select w.iv,w.ws,t_rel::int as t,strike,
 min(btc_mid) over tail trough,max(btc_mid) over tail peak,count(btc_mid) over tail n
 from '../historical_tape_90d/tape/dt=*.parquet' b join 'windows.csv' w on b.condition_id=w.cid
 join anchors a on a.ws=w.ws
 where t_rel between w.iv*20 and w.iv*60-1
 window tail as (partition by w.iv,w.ws order by t_rel rows between current row and unbounded following)
)
select iv,ws,t,trough<=strike up_touch,peak>=strike down_touch
from path where n=iv*60-t and
 ((iv=15 and t in (300,480,660)) or (iv=60 and t in (1200,2100,3000)))
) to 'touches.csv' (header);
