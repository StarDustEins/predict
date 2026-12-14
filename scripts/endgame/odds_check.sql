-- Execute in data/research/odds_paths. Independent first-event and fill checks.
set threads=4;
set memory_limit='3GB';
create temp view archive as from '../intraday/paths.parquet';
create temp table trade as from 'orders.csv' where strategy in ('flip','mid_catch');
create temp table selected as
with possible as (
 select iv,ws,t,r,z>0 as side, abs(z) lead_now, ua+da book_sum, age_ms,
 if(z>0,ua,da) ask, if(z>0,ub,db) bid, if(z>0,uq,dq) depth
 from archive where (iv=15 and r between 30 and 180) or (iv=60 and r between 601 and 1800)
), states as (
 select p.*,if(p.side,b.ua,b.da) prev_ask, if(p.side,b.ub,b.db) prev_bid,
    if(p.side,b.z,-b.z) prev_lead
 from possible p join archive b on p.iv=b.iv and p.ws=b.ws and p.t=b.t+30
 where p.lead_now>0 and p.ask between .55 and .95 and p.depth>=5 and p.bid>0
 and p.ask>p.bid and p.ask-p.bid<=.03000001 and p.book_sum between .99999999 and 1.03000001
 and p.age_ms between 0 and 3000 and b.age_ms between 0 and 3000
 and b.ua+b.da between .99999999 and 1.03000001
), earliest as (
 select * from states where prev_bid>0 and prev_ask>prev_bid and prev_ask-prev_bid<=.03000001
 and lead_now-prev_lead>=.25 and
 ((iv=15 and ask-prev_ask>=.01999999) or (iv=60 and abs(ask-prev_ask)<=.01000001))
 qualify row_number() over(partition by iv,ws order by t)=1
)
select * from earliest where iv=60 or (prev_lead<=0 and ask<.8);
select count(*) signals, if(countif(s.t is null or c.t is null or c.t<>s.t or c.up<>s.side
 or abs(c.ask-s.ask)>1e-8)>0 or count(*)<>count(distinct (iv,ws)),error('signal mismatch'),'ok') as selection
from selected s full outer join (from trade where delay=2) c using(iv,ws);

create temp table joined as
with arrivals as (
 select o.*,if(o.up,p.ua,p.da) px,if(o.up,p.uq,p.dq) depth2, o.up=m.won as correct,
 if(o.iv=15,.05,.01) rate
 from trade o left join archive p on p.iv=o.iv and p.ws=o.ws and p.t=o.t+o.delay
 join '../intraday/markets.csv' m on o.iv=m.iv and o.ws=m.ws
)
select *, if(px>0 and px<=ask+1e-8 and depth2>0,least(5,depth2),0) q
from arrivals;
select count(*) attempts,if(count(*)<>5*(select count(*) from selected) or
 countif(correct<>win or abs(q-qty)>1e-8 or abs(q*(correct::int-coalesce(px+rate*px*(1-px),0))-pnl)>1e-7)>0,
 error('arrival or payout mismatch'),'ok') as verification from joined;

copy (
 select strategy,delay,if(ws<if(iv=15,1793577600,1795996800),'early','late') phase,
 count(*) attempts,countif(q>0) filled, countif(correct and q>0) wins,
 countif(q>0 and old_p is not null and prob is not null) estimates,
 avg(old_p) filter(q>0 and prob is not null) mean_old_p,
 avg(prob) filter(q>0 and old_p is not null) mean_p,
 median(old_odds) filter(q>0) odds_before,median(odds) filter(q>0) odds_now,
 median(t) filter(q>0) typical_t,median(r) filter(q>0) typical_r,
 avg(ask) filter(q>0) mean_signal,avg(price) filter(q>0) mean_fill,
 sum(pnl) net,sum(limit_pnl) no_improve,sum(limit_pnl-.01*q) strict_net,
 sum(pnl) filter(up) net_up,sum(pnl) filter(not up) net_down,
 countif(q>0 and ws>=1796994000) last_fills,sum(pnl) filter(ws>=1796994000) last_net,
 sum(pnl) filter(q>=5) full_only,
 sum(pnl) filter(price<=ask-.01+1e-8) save_cent, countif(q>0 and price<=ask-.01+1e-8) save_fills
 from joined group by all order by strategy,phase,delay
) to 'audit.csv' (header);

-- Summarize how fixed-price crossover candidates performed by remaining time.
copy (
 select iv,strategy,ws,cid,t,r,up,z,dz,ask-diff as prior_ask,ask,old_p,prob,old_odds,odds,
 arrival_ask,arrival_depth,qty,win,cost,pnl,limit_pnl
 from trade where delay=2 order by ws,iv
) to 'watch.csv' (header);

-- Follow the side chosen at t=0; earlier values describe that same side retrospectively.
-- Use the same event set for each point within each selection, with separate depth caveats.
create temp table followup as
with samples as (
  select a.iv,a.ws,a.t,a.up,a.qty,a.win,a.arrival_ask,a.cost,a.strategy,prior_ask,
   if(a.ws<if(a.iv=15,1793577600,1795996800),'early','late') phase,
   unnest([-30,-20,-10,-5,0,2,5,10,20]) dt
  from 'watch.csv' a
)
select a.*,if(a.up,p.ua,p.da) side_ask,if(a.up,p.ub,p.db) bid,
  if(a.up,p.odds_up,p.odds_down) decimal_odds, if(a.up,p.p_up,1-p.p_up) est,
  if(a.up,p.break_up,p.break_down) hurdle,p.age_ms
from samples a left join archive p on a.iv=p.iv and a.ws=p.ws and a.t+a.dt=p.t;
copy (
 with cohorts as (
 select *, countif(side_ask>0 and bid>0 and age_ms between 0 and 3000 and est is not null)
 over (partition by iv,ws)=9 complete from followup
 ), grouped as (
 select c.*,k.selection from cohorts c cross join (values ('all'),('filled'),('complete'),('filled_complete')) k(selection)
 where k.selection='all' or (k.selection='complete' and complete)
    or (k.selection='filled' and qty>0) or (k.selection='filled_complete' and qty>0 and complete)
 )
 select iv,phase,selection,dt,count(*) n,count(est) n_prob,count(side_ask) n_ask,avg(win::int) realized,
  avg(est) hist,avg(side_ask) mean_ask,avg(bid) mean_bid,median(decimal_odds) median_odds,
  avg(hurdle) mean_hurdle,avg(bid-if(iv=15,.05,.01)*bid*(1-bid)) net_bid
 from grouped group by all order by iv,phase,selection,dt
) to 'trajectories.csv' (header);
