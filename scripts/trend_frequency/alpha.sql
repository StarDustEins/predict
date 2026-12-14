-- Run from data/research/trend_frequency. Signal features and future quotes are exported separately.
set threads=5;
set memory_limit='2GB';
create temp table w as
select ws,iv,day,cid,twap,won,t::int orig,up orig_up,ask orig_ask,cap orig_cap
from read_csv('opportunities_*.csv',union_by_name=true);
create temp table obs as
select *,orig t, false late from w where orig is not null
union all
select w.*,k::int t, true late from w,
    lateral range(if(iv=15,775,3515),iv*60-29,10) r(k)
where orig is null and twap
union all
-- Shadow-only 15m first signals excluded by the existing sigma band.
select w.*,b.sec::int t,false late
from w join '../horizons_1544/signal.csv' b using(ws,iv)
where b.iv=15 and b.lag=0 and w.orig is null and b.age between 0 and 1000
    and b.b0<b.a0 and (b.sigma<6 or b.sigma>10);
update obs set orig_up=(b.up=1),orig_ask=b.a0,orig_cap=b.cap
from '../horizons_1544/signal.csv' b
where obs.orig is null and not obs.late and obs.ws=b.ws and b.lag=0 and b.iv=15;
-- Each observation is identified by the original listing and clock. No future fills in features.
create temp table req as
select cid,t,k,(t+k) book_t from obs cross join (values (-30),(-10),(0),(1),(2),(4),(5),(8)) v(k);
create temp table books as
select r.cid,r.t,r.k,b.up_ask ua,b.up_bid ub,b.dn_ask da,b.dn_bid db,
    b.up_ask_sz uq,b.up_bid_sz uqb,b.dn_ask_sz dq,b.dn_bid_sz dqb,
    b.ts_ms-b.last_book_change_ms age
from '../historical_tape_90d/tape/dt=*.parquet' b
join req r on b.condition_id=r.cid and b.t_rel=r.book_t;
create temp table px as
select (ts_ms+1)//1000 stamp,btc_mid btc,eth_mid eth
from '../historical_tape_90d/spot_1s.parquet';
create temp table anchor as
select ((stamp-1)//900+1)*900 ws,avg(btc) twap_open,arg_max(btc,stamp) last_open
from px where (stamp-1)%900>=840 group by all having count(btc)=60;
create temp table partial as
select s.cid,s.t,sum(p.btc) running,count(p.btc) n
from (select *,ws+iv*60 fin from obs where late and t>iv*60-59) s
join (select *,((stamp-1)//900+1)*900 fin from px where (stamp-1)%900>=840) p
on p.fin=s.fin and p.stamp<=s.ws+s.t-1 group by all;
create temp table intel as
select ts_ms//1000 stamp,spot_ofi_5m sf,spot_ofi_1h slow,perp_ofi_5m pf,
    perp_ofi_15m ps,btc_ret_5m_bps r5,cb_prem_z_4h cb,coinbase_prem_bps prem,
    coinbase_prem_bps-lag(coinbase_prem_bps,5) over(order by ts_ms) cb_move,
    dbasis_5m_bps basis,spot_rv_60m_bps rv,dvol_1m_bps dv,iv_rv60_ratio vr
from '../historical_tape_90d/intel.parquet' where symbol='BTC';
create temp table signals as
with joined as (
select s.*,s.iv*60-s.t tau,p.stamp last_spot,i.stamp last_intel,
    p.btc,coalesce(u.n,0) fixed,
    (coalesce(u.running,0)+(60-coalesce(u.n,0))*p.btc)/60 projection,
    if(s.twap,a.twap_open,a.last_open) strike,
    1e4*ln(p.btc/d.btc) ret10,1e4*ln(p.btc/e.btc) ret30,1e4*ln(p.eth/e.eth) eth30,
    1e4*ln(p.btc/f.btc) ret120,1e4*ln(p.eth/f.eth) eth120,
    i.* exclude(stamp)
from obs s
left join anchor a using(ws)
left join partial u using(cid,t)
left join px p on p.stamp=s.ws+s.t-1
left join px d on d.stamp=s.ws+s.t-11
left join px e on e.stamp=s.ws+s.t-31
left join px f on f.stamp=s.ws+s.t-121
left join intel i on i.stamp=((s.ws+s.t-1)//60)*60
), chosen as (
select *,if(late,projection>=strike,orig_up) up from joined
)
select s.* exclude(won),if(s.up,1,-1) side,
    if(s.up,b.ua,b.da) ask,if(s.up,b.ub,b.db) bid,b.ua+b.da pair_ask,
    if(s.up,b.uq,b.dq) depth,if(s.up,b.uqb,b.dqb) bid_depth,b.age,
    if(s.up,c.ua,c.da) ask10,if(s.up,c.uq,c.dq) depth10,if(s.up,c.uqb,c.dqb) bid10,
    if(s.up,g.ua,g.da) ask30
from chosen s
left join books b on s.cid=b.cid and s.t=b.t and b.k=0
left join books c on s.cid=c.cid and s.t=c.t and c.k=-10
left join books g on s.cid=g.cid and s.t=g.t and g.k=-30;
copy (select * from signals order by iv,ws,t) to 'alpha/signals.parquet' (format parquet);
copy (select b.cid,b.t,b.k,if(s.up,b.ua,b.da) a,if(s.up,b.uq,b.dq) q
      from books b join signals s using(cid,t) where b.k>0)
    to 'alpha/execution.parquet' (format parquet);
