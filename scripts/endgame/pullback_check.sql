-- Run from data/research/pullback after pullback_stress and pullback_timing.
set threads=4;
set memory_limit='3GB';
create temp table main as from 'candidates.csv';
create temp view market as from '../intraday/markets.csv';
create temp view px as from '../intraday/paths.parquet';
-- The immediate comparator must equal the previous experiment, including empty fills.
select count(*) baseline,
  if(countif(x.ws is null or y.ws is null or x.t<>y.t or x.up<>y.up or
    abs(x.pnl-y.pnl)>1e-8 or abs(x.qty-y.qty)>1e-8)=0,'ok',error('comparator changed')) as same
  from (from main where rule='now') x full join '../odds_paths/watch.csv' y using(iv,ws);
create temp table attempts as
select 'candidates' src,iv,ws,t,up,rule,"offset" held,delay,"limit" cap,qty,pnl,win from main
union all select 'timing',iv,ws,t,up,rule,"offset",delay,"limit",qty,pnl,win from 'timing_orders.csv'
union all select 'combined',iv,ws,t,up,rule,"offset",delay,"limit",qty,pnl,win from 'portfolio_orders.csv';
with raw as (
 select a.*,m.won=a.up correct,if(a.up,p.ua,p.da) ask,if(a.up,p.uq,p.dq) depth
 from attempts a join market m using(iv,ws)
 left join px p on a.iv=p.iv and a.ws=p.ws and p.t=if(a.held>=0,a.t+a.held+a.delay,-1)
), fills as (
 select *,if(held>=0 and ask>0 and ask<=cap+1e-8 and depth>0,least(5,depth),0) amount
 from raw
)
select src,count(*) checks,if(countif(correct::int<>win or abs(amount-qty)>1e-8 or
 abs(amount*(correct::int-coalesce(ask+if(iv=15,0.05,0.01)*ask*(1-ask),0))-pnl)>1e-8)=0,
 'ok',error('execution mismatch')) as verification from fills group by all;
select if(count(*)=count(distinct(iv,ws,policy)),'ok',error('repeated attempts')) as unique_plan
from 'portfolio_orders.csv';
copy (
 select iv,rule,count(*) anchors,countif("offset">=0) attempts,countif(qty>0) fills,
 countif(qty>0 and win=1) wins, sum(qty) shares,sum(cost) spend,sum(pnl) net,
 sum(qty*win)/nullif(sum(qty),0) hit,sum(cost)/nullif(sum(qty),0) hurdle,
 sum(delta) incremental,sum(saved) common_savings,sum(avoided) avoided_losses,
 sum(missed) missed_profit,sum(extra) other_fills_pnl,
 countif(qty0>0 and qty>0) common_fills,countif(qty0>0 and qty>0 and price<price0-1e-8) cheaper,
 countif(qty0>0 and qty=0 and win=1) skipped_winners,countif(qty0>0 and qty=0 and win=0) skipped_losers,
 countif(qty0=0 and qty>0) extra_fills, median(held) filter(held>=0) median_wait,
 avg(anchor) filter(qty>0) anchor_ask,avg(price) filter(qty>0) avg_paid,
 avg(1/(anchor+if(iv=15,.05,.01)*anchor*(1-anchor))) filter(qty>0) old_odds,
 avg(1/(price+if(iv=15,.05,.01)*price*(1-price))) filter(qty>0) fill_odds,
 countif(qty>0 and p is not null and initial_p is not null) paired_estimates,
 avg(initial_p) filter(qty>0 and p is not null) p_initial,
 avg(p) filter(qty>0 and initial_p is not null) p_decision
 from (select *,"offset" held from main) group by all order by iv,rule
) to 'attribution.csv' (header);
