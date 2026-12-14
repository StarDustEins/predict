-- From project root: duckdb -bail :memory: < scripts/audit_convex15_merge.sql
.read scripts/audit_convex15_t60.sql
create temp table positions as
select ws,sec,dir,win,theta,px+theta*px*(1-px) as paid,least(5,sz) as qty,pnl
from fills where lag=0 and delay_s=2;

-- Signal spot is already lagged one second in leader_discount/t60.sql.
create temp table grid as
with ticks as (
 select p.*,t,spot,age,if(dir=1,da,ua) as ask,if(dir=1,db,ub) as bid,
 if(dir=1,das,uas) as depth,
 if(count(spot) over w=60,avg(spot) over w,null) as m
 from 'data/research/leader_discount/t60.csv.gz' b join positions p using(ws)
 where b.iv=15
 window w as (partition by ws order by t range between 59 preceding and current row)
)
select *,dir*(spot-lag(spot,10) over w)<=0 as stalled,
 dir*(m-lag(m,10) over w)<=0 as adverse,
 1-paid-ask-theta*ask*(1-ask) as locked
from ticks window w as (partition by ws order by t);
select count(distinct ws) as covered,count(*)-count(distinct (ws,t)) as duplicates from grid;

-- One attempt at first trigger. Require enough inventory for a five-share order.
create temp table attempts as
select g.*,floor_c,rule from grid g
cross join (values (3),(5),(10),(15)) floors(floor_c)
cross join (values ('profit'),('stall'),('both'),('late_both')) rules(rule)
where t>=sec+12 and t<=810 and age between 0 and 1000 and qty=5
and ask>bid and bid>0 and ask<1 and depth>=qty and locked>=floor_c/100
and case rule when 'profit' then true when 'stall' then stalled
 when 'both' then stalled and adverse else stalled and adverse and t>=720 end
qualify row_number() over(partition by ws,floor_c,rule order by t)=1;

create temp table results as
with orders as (
 select a.*,delay,if(b.ask<=a.ask+.0200001 and b.ask>0 and b.locked>=a.floor_c/100
 and b.depth>0,least(a.qty,b.depth),0) as matched,b.locked as realized
 from attempts a cross join (values (1),(2),(5)) delays(delay)
 left join grid b on b.ws=a.ws and b.t=a.t+delay
)
select *,if(matched>0,matched*realized,0) as secured,
 if(matched>0,matched*(realized-win+paid),0) as delta from orders;
select rule,floor_c,delay,count(*) as attempts,countif(matched>0) as locks,
 countif(matched>0 and win=0) as saved,round(sum(secured),2) as secured,
 round(sum(delta) filter(win=0),2) as avoided,round(sum(delta) filter(win=1),2) as forgone,
 round(sum(delta),2) as change,round(sum(delta)+(select sum(pnl) from positions),2) as net
from results group by all order by rule,floor_c,delay;

-- Equity at window close, including untriggered windows and unmatched shares.
with scenarios as (
 select distinct rule,floor_c from results where delay=2
 union all select 'hold',0
), equity as (
 select s.*,f.ws, sum(f.pnl+coalesce(r.delta,0)) over w as balance,
 sum(if(not f.turned and f.rolls,coalesce(r.delta,0),0)) over w as subset_change,
 sum(if(not f.turned and f.rolls and r.matched>0,1,0)) over w as subset_locks
 from fills f cross join scenarios s left join results r
 on f.ws=r.ws and s.rule=r.rule and s.floor_c=r.floor_c and r.delay=2
 where f.lag=0 and f.delay_s=2
 window w as (partition by s.rule,s.floor_c order by f.ws)
), dd as (
 select *,greatest(0,max(balance) over(partition by rule,floor_c order by ws))-balance as drawdown
 from equity
)
select rule,floor_c,round(max(drawdown),2) as max_dd,max(subset_locks) as subset_locks,
 round(arg_max(subset_change,ws),2) as subset_change from dd group by all order by 1,2;
select rule,floor_c,delay,countif(matched>0) as locks,round(sum(delta),2) as subset_change,
 round(sum(delta) filter(r.ws<1789257600+30*86400),2) as first30,
 round(sum(delta) filter(r.ws>=1789257600+30*86400 and r.ws<1789257600+60*86400),2) as middle30,
 round(sum(delta) filter(r.ws>=1789257600+60*86400),2) as last30
from results r join fills f using(ws) where f.lag=0 and f.delay_s=2 and not f.turned and f.rolls
group by all order by 1,2,3;
