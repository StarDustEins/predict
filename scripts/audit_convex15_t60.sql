-- Run from project root with duckdb -bail :memory: < scripts/audit_convex15_t60.sql
-- First FAK only. Hold original limit fixed for delay sensitivity.
create temp table signals as
select *, 2*up-1 as dir,
 greatest(cap,
   if(a0+.05+theta*(a0+.05)*(.95-a0)<=fair-.03005,a0+.05,cap),
   if(a0+.06+theta*(a0+.06)*(.94-a0)<=fair-.03005,a0+.06,cap)) as lim
from 'data/research/horizons_1544/signal.csv'
where iv=15 and age between 0 and 1000 and b0<a0 and sigma between 6 and 10;

-- Close stamped at second boundary minus 1 ms. Use the 70 known seconds only.
create temp table paths as
with ticks as (
 select ws, lag, dir, k, btc_mid as px from signals
 cross join range(70) offsets(k)
 join 'data/research/historical_tape_90d/spot_1s.parquet'
 on ts_ms=(ws+sec-lag-k)*1000-1
)
select ws,lag,dir,
 avg(px) filter(k<60) as m,
 avg(px) filter(k>=10) as prev,
 avg(px) filter(k>=50 and k<60) as departing,
 max(px) filter(k=0) as spot,
 -- Impulse target uses book time minus 10s even with delayed spot.
 max(px) filter(k=10-lag) as past
from ticks group by all having count(px)=70 and count(distinct k)=70;

create temp table sample as
select s.*, departing, dir*(m-prev)>0 as turned, dir*(spot-departing)>0 as rolls,
 dir*1e4*ln(spot/past) as measured
from signals s join paths using(ws,lag,dir);
select lag,count(*) as n, countif(abs(measured-impulse)>.0001) as mismatches from sample group by lag;

create temp table fills as
with prices as (
 select *, unnest([2,7,12]) as delay_s, unnest([a2,a7,a12]) as px,
 unnest([q2,q7,q12]) as sz from sample
)
select *,least(5,sz)*(win-px-theta*px*(1-px)) as pnl
from prices where px>0 and px<=lim+1e-9 and sz>0 and sec+delay_s-2<765;

select lag,delay_s,turned,rolls,count(*) as n,sum(win) as wins,
 round(avg(win)*100,1) as win_pct,round(sum(pnl),2) as net
from fills group by grouping sets ((lag,delay_s),(lag,delay_s,turned),(lag,delay_s,turned,rolls))
order by lag,delay_s,turned nulls first,rolls nulls first;

-- Wait ten seconds, then test actual T60 change and spot follow-through.
-- Only for the delayed decision. Never apply these fields to original fills.
with later as (
 select ws,lag,avg(btc_mid) as incoming from signals
 cross join range(1,11) offsets(k)
 join 'data/research/historical_tape_90d/spot_1s.parquet'
 on ts_ms=(ws+sec-lag+k)*1000-1
 group by all having count(btc_mid)=10
)
select lag, dir*(incoming-departing)>0 as confirmed,r10>0 as continued,
 count(*) as n,sum(win) as wins,round(sum(pnl),2) as net
from fills join later using(ws,lag) where delay_s=12 group by all order by 1,2,3;

-- Ex-post diagnostics only.
select lag,turned,rolls,count(*) as n,countif(r10>0) as continued,
 countif(r10>0 and win=0) as continued_lost,
 round(sum(pnl) filter(ws<1789257600+30*86400),2) as first30,
 round(sum(pnl) filter(ws>=1789257600+30*86400 and ws<1789257600+60*86400),2) as middle30,
 round(sum(pnl) filter(ws>=1789257600+60*86400),2) as last30
from fills where delay_s=2 group by grouping sets ((lag),(lag,turned,rolls)) order by 1,2,3;
