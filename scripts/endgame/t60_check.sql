-- Run from data/research/t60_entry. Independently reconstruct decisions from the 1Hz archive.
set threads=4;
set memory_limit='3GB';
create temp table sent as from 'orders.csv.gz';
create temp table ticks as
with prices as (
 select p.* exclude(z), m.won, a.rate, a.ref, ua between .90 and .97 u, da between .90 and .97 d,
    avg(spot) over (partition by p.iv,p.ws order by t rows 59 preceding) rolling_px,
    avg(spot) over (partition by p.iv,p.ws order by t rows between 64 preceding and 5 preceding) prev_px
 from '../intraday/paths.parquet' p join '../intraday/markets.csv' m using(iv,ws)
 join 'thresholds.csv' a on m.iv=a.iv and m.ws=a.ws and m.cid=a.cid
 where r between 1 and 124
)
select *,if(u,1,-1) as sgn, if(u,ua,da) best, if(u,uq,dq) depth,
 if(u,ub,db) bid, (if(u,projected>ref,projected<ref)
 and (if(u,rolling_px>ref,rolling_px<ref) or if(u,rolling_px>=prev_px,rolling_px<=prev_px))) strong
from prices where r<=60;
create temp table good as
select * from ticks where r>=3 and coalesce(u,false)<>coalesce(d,false) and depth>0
 and age_ms between 0 and 3000 and bid>0 and bid<best;
create temp table anchor as
select iv,ws,sgn,max(r) initial_r from good group by iv,ws,sgn
qualify row_number() over(partition by iv,ws order by initial_r desc)=1;
-- The 2s fallback is conditional on the price still being in the band and the same side.
create temp table expected as
select iv,ws,sgn,rule,max(r) first_r
from good join anchor using(iv,ws,sgn)
cross join (values ('now'),('again'),('repeat'),('wait_weak'),('weak_repeat')) t(rule)
where rule in ('now','again','repeat') or strong or r<=initial_r-2 group by all;
with actual as (
 select * from sent where size=100 and attempt=1
 and rule in ('now','again','repeat','wait_weak','weak_repeat')
)
select count(*) first_orders,
  if(countif(first_r is null or r is null or first_r<>r or up<>(sgn=1) or abs(cap-.97)>1e-8)=0,
     'ok',error('first signal differs')) as decision
from expected full join actual using(iv,ws,rule);

create temp table checked as
with raw as (
 select a.*,x.won=a.up correct,x.rate,if(a.up,y.ua,y.da) px,if(a.up,y.uq,y.dq) qty,
 x.best expected_ask,x.sgn,x.depth booksize,y.age_ms a_age
 from sent a left join good x using(iv,ws,r)
 left join ticks y on y.iv=a.iv and y.ws=a.ws and y.r=a.r-a.delay
), calc as (
 select *,if(px>0 and px<=cap+1e-8 and qty>0,least(size,qty),0) amt
 from raw
)
select *,amt*(correct::int-coalesce(px+if(iv=15,.05,.01)*px*(1-px),0)) gain,
 amt*(correct::int-coalesce(px+rate*px*(1-px),0)) historical
from calc;
select count(*) orders, if(countif(sgn is null or (sgn=1)<>up or abs(ask-expected_ask)>1e-8
 or abs(depth-booksize)>1e-8 or win<>correct or abs(q-amt)>1e-8 or abs(gain-pnl)>1e-8
 or abs(historical-archive_net)>1e-8 or (q>0 and abs(price-px)>1e-8))=0,
 'ok',error('mismatch in fill')) as execution from checked;
with pairs as (
 select *,lag(r) over seq prior_r,lag(px>cap+1e-8 and qty>0 and a_age between 0 and 3000)
 over seq terminal_zero,lag(up) over seq prior_side
 from checked window seq as (partition by iv,ws,size,rule order by attempt)
)
select count(*) retries,if(countif(not coalesce(terminal_zero,false) or prior_side<>up
 or prior_r-r<delay+1)=0,'ok',error('unsafe retry')) as terminal from pairs where attempt>1;
with actual as (
 select iv,size,rule,count(distinct ws) signals,count(*) orders,countif(amt>0) fills,
 countif(amt>=size) complete,sum(gain) net,sum(historical) archive,
 count(distinct ws) filter(where amt>0) nfilled from checked group by all
)
select count(*) batches,if(countif(a.net is null or b.net is null or a.signals<>b.signals
 or a.orders<>b.orders or a.fills<>a.nfilled or a.fills<>b.fills or a.complete<>b."full"
 or abs(a.net-b.net)>1e-6 or abs(a.archive-b.archive)>1e-6)=0,
 'ok',error('summary mismatch')) as totals from actual a full join 'timing_all.csv' b using(iv,size,rule);

-- Ex post attribution. Never filter the signal on later depth.
copy (
 select iv,rule,size,countif(amt=size) complete,countif(amt=size and correct) full_wins,
 sum(gain) filter(where amt=size) full_net,sum(gain) filter(where amt<size) partial_net,
 countif(amt>0 and amt<5) tiny,sum(gain) filter(where amt>=5) ge5_net,
 countif(amt>0 and px<.90 and not correct) below_losses,
 sum(gain) filter(where amt>0 and px<.90) below_net
 from checked group by all order by iv,rule,size
) to 'depth.csv' (header);
