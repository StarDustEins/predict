-- From repository root: mkdir -p data/research/convex15_v4
-- duckdb -bail :memory: < scripts/convex15_v4.sql
-- Use the same V3 first-signal pool and EV-preserving limits as the prior audit.
.read scripts/audit_convex15_t60.sql
create macro cost(p) as (p + .05*p*(1-p));
create macro check_ok(ok,msg) as (if(ok,'ok',error(msg)));
select check_ok(cost(.50)=.5125 and cost(.45)-.45=cost(.55)-.55,'fee curve');

-- t60.csv.gz already lags spot by one second. Recover current observable
-- close (stamped t minus 1ms) directly from spot_1s for both decisions.
create temp table tape as
select b.ws,t,b.age,btc_mid as s,strike,dir,sec,sigma,lim,win,turned,rolls,
 if(dir=1,ua,da) as ask,if(dir=1,ub,db) as bid,if(dir=1,uas,das) as depth,
 if(dir=1,da,ua) as opp,if(dir=1,db,ub) as obid,if(dir=1,das,uas) as osz
from 'data/research/leader_discount/t60.csv.gz' b
join sample a on a.ws=b.ws and a.lag=0 and b.iv=15
join 'data/research/historical_tape_90d/spot_1s.parquet' on ts_ms=(b.ws+t)*1000-1
where t between sec-70 and 815;
select count(distinct ws),check_ok(count(distinct ws)=711 and count(*)=count(distinct(ws,t))
 and count(s)=count(*) and count(*)=sum(if(t=sec,886-sec,0)),'missing ticks') from tape;

-- Directional bps. Compare ten seconds of sustainable movement with the
-- pace required to reach strike by the midpoint of the last minute.
create temp table model as
with averages as (
 select *,avg(s) over(partition by ws order by t rows 59 preceding) as m,
 avg(s) over(partition by ws order by t rows between 59 preceding and 50 preceding) as old10
 from tape
), changes as (
 select *,dir*1e4*ln(s/lag(s,5) over w) as r5,
 dir*1e4*ln(s/lag(s,10) over w) as r10,
 dir*1e4*ln(s/lag(s,20) over w) as r20,
 dir*1e4*ln(m/lag(m,10) over w) as slope,
 dir*1e4*ln((m+(s-old10)/6)/m) as roll10,
 dir*1e4*ln(s/strike) as gap
 from averages window w as (partition by ws order by t)
), scores as (
 select *, greatest(0,-gap)*10/(870-t) as required,
 .25*(2*r5)+.5*r10+.25*(r20/2) as pace,
 (not turned and rolls) as fragile
 from changes where t>=sec
)
select *,pace+least(0,slope)+least(0,roll10)-required as strength,
 -- Logistic approximation to a normal CDF. Only extrapolate one 10s impulse.
 1/(1+exp(-1.7*(gap+greatest(-sigma,least(sigma,pace))+slope)
 / (sigma*sqrt((860-t)/60)))) as hold_value
from scores;
select check_ok(countif(abs(model.r10-impulse)>.0001 or abs(ask-a0)>.00001)=0,'alignment')
from model join sample using(ws) where t=model.sec and sample.lag=0;

-- V4 keeps the ordinary V3 trades. In a mechanical turn demand positive
-- five-second follow-through and enough speed to overcome T60 drag.
create temp table entries as
with first_try as (
 select m.ws,m.sec,m.fragile,m.strength,m.r5,m.r20,m.gap,m.slope,m.roll10,
 m.win,m.lim,m.dir,d, retry, f.ask as px,f.depth as sz,
 f.ask<=m.lim+1e-9 and f.ask>0 and f.depth>0 as filled
 from model m cross join (values (1,false),(2,false),(5,false),(2,true)) scenarios(d,retry)
 join tape f on f.ws=m.ws and f.t=m.sec+d where m.t=m.sec
), attempts_v4 as (
 select a.* exclude(px,sz), if(filled,px,b.ask) as entry_px,
 least(5,if(filled,sz,b.depth)) as qty, a.sec+d+if(filled,0,3) as entry_t
 from first_try a join tape q on q.ws=a.ws and q.t=a.sec+3
 join tape b on b.ws=a.ws and b.t=a.sec+3+d
 where filled or (retry and not filled and q.t<765 and q.age between 0 and 1000
 and q.ask between .18 and a.lim+1e-9 and q.depth>0 and q.ask-q.bid between .00001 and .040001
 and q.obid>0 and q.obid<q.opp and q.ask+q.opp between .999999 and 1.040001
 and b.ask>0 and b.ask<=a.lim+1e-9 and b.depth>0)
)
select *,not fragile or (strength>0 and r5>0) as admitted,
 qty*(win-cost(entry_px)) as base from attempts_v4;
select check_ok(count(*)=519 and round(sum(base),2)=100.96,'V3 parity')
from entries where d=2 and not retry;

-- Reassess fragile entries every second. Lock at least 5 cents after both
-- fees and beat estimated hold by 2 cents, even at the submitted tick limit.
create temp table locks as
with candidates as (
 select e.ws,e.d,e.retry,m.t,m.opp,m.hold_value,m.strength as exit_strength,
 least(1-cost(entry_px)-.05,1-m.hold_value-.02) as budget
 from entries e join model m using(ws)
 where e.fragile and e.qty=5 and m.t between entry_t+10 and 810
 and m.strength<=0 and m.r5<=0 and m.age between 0 and 1000
 and m.obid>0 and m.opp-m.obid between .00001 and .040001 and m.osz>=5
 and m.ask+m.opp between .999999 and 1.040001 and cost(m.opp)<=budget+1e-9
 qualify row_number() over(partition by e.ws,e.d,e.retry order by m.t)=1
), limits as (
 select *,case when cost(opp+.02)<=budget+1e-9 then opp+.02
 when cost(opp+.01)<=budget+1e-9 then opp+.01 else opp end as lock_cap from candidates
)
select l.*,b.opp as exit_px,
 if(b.opp>0 and b.opp<=lock_cap+1e-9 and b.osz>0,least(5,b.osz),0) as matched
from limits l join tape b on l.ws=b.ws and b.t=l.t+l.d;
select check_ok(countif(cost(lock_cap)>budget+1e-8)=0,'lock limit') from locks;

create temp table ledger as
with variants as (
 select e.*,strategy,if(use_lock,l.t,null) as trigger_t,if(use_lock,l.hold_value,null) as hold_value,
 if(use_lock,l.exit_strength,null) as exit_strength,if(use_lock,l.lock_cap,null) as lock_cap,
 if(use_lock,coalesce(l.matched,0),0) as paired,if(paired>0,l.exit_px,null) as hedge_px
 from entries e left join locks l using(ws,d,retry)
 cross join (values ('V3',false,false),('momentum',true,false),
 ('merge',false,true),('V4',true,true),('persistent_only',true,false),('V4_persistent',true,true)) v(strategy,gate,use_lock)
 where (not gate or admitted) and (strategy not in ('persistent_only','V4_persistent') or not fragile or (r20>0 and r5>=.5*3.5))
)
select *,qty*(cost(entry_px)-entry_px) as fee1,
 coalesce(paired*(cost(hedge_px)-hedge_px),0) as fee2,
 coalesce(paired*(1-cost(hedge_px)-win),0) as delta,
 base+delta as pnl,(ws-1789257600)//86400 as day_id
from variants;
select check_ok(countif(paired>0 and 1-cost(hedge_px)-cost(entry_px)<.049999)=0
 and countif(abs(pnl-((qty-paired)*win+paired-qty*entry_px-coalesce(paired*hedge_px,0)-fee1-fee2))>1e-8)=0
 and count(*)=count(distinct(strategy,d,retry,ws)),'ledger') from ledger;
create temp table summary as
with curve as (
 select *,sum(pnl) over(partition by strategy,d,retry order by ws) as equity from ledger
), risk as (
 select *,greatest(0,max(equity) over(partition by strategy,d,retry order by ws))-equity as dd
 from curve
)
select d,retry,strategy,count(*) as fills,countif(pnl>0) as profitable,countif(paired>0) as locks,
 round(sum(fee1),3) as entry_fees,round(sum(fee2),3) as hedge_fees,round(sum(delta),2) as merge_gain,
 round(sum(pnl),2) as net,round(max(dd),2) as max_dd,
 round(sum(pnl) filter(day_id<30),2) as first30,
 round(sum(pnl) filter(day_id between 30 and 59),2) as middle30,
 round(sum(pnl) filter(day_id>=60),2) as last30,
 round(sum(pnl-.01*(qty+paired)),2) as extra_1c
from risk group by all order by d,retry,strategy;
from summary;
copy summary to 'data/research/convex15_v4/summary.csv' (header);
copy (from ledger order by d,retry,strategy,ws) to 'data/research/convex15_v4/trades.csv' (header);
create temp table fee_band as select strategy,countif(entry_px between .45 and .55) as near_entry,
 countif(coalesce(hedge_px between .45 and .55,false)) as near_hedge,
 round(sum(if(entry_px between .45 and .55,fee1,0)+if(hedge_px between .45 and .55,fee2,0)),4) as near_fee
from ledger where d=2 and not retry group by strategy;

from fee_band;
copy fee_band to 'data/research/convex15_v4/fee_band.csv' (header);

-- Paired daily differences. Include all zero-trade days, sample circular
-- three-day blocks, keep the same day draws for every alternative.
create temp table daily as
with totals as (
 select strategy,day_id,sum(pnl) as net from ledger where d=2 and not retry group by all
)
select v.strategy,i.day_id,coalesce(a.net,0)-coalesce(b.net,0) as diff
from (select distinct strategy from totals where strategy<>'V3') v cross join range(90) i(day_id)
left join totals a on a.strategy=v.strategy and a.day_id=i.day_id
left join totals b on b.strategy='V3' and b.day_id=i.day_id;
create temp table uncertainty as
with blocks as (
 select a.strategy,a.day_id,sum(b.diff) as gain from daily a join daily b
 on a.strategy=b.strategy and (b.day_id-a.day_id+90)%90<3 group by all
), draws as (
 select rep,strategy,sum(gain) as gain from range(10000) trials(rep)
 cross join range(30) picks(k) join blocks on day_id=hash(rep,k,15)%90 group by all
)
select strategy,round(quantile_cont(gain,.025),2) as low95,round(quantile_cont(gain,.975),2) as high95
from draws group by strategy order by strategy;
from uncertainty;
copy uncertainty to 'data/research/convex15_v4/uncertainty.csv' (header);
select strategy,countif(paired>0 and win=0) as saved,countif(paired>0 and win=1) as early,
 round(sum(delta) filter(win=0),2) as rescued,round(sum(delta) filter(win=1),2) as lost
from ledger where d=2 and not retry group by strategy;
