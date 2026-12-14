-- From data/research/trend_frequency. Keep one BTC listing per interval and start.
set threads=6;
create temp table windows as
select window_start_sec ws,interval_mins iv,condition_id cid,official_winner='Up' won,
       slug like 'btc-updown-%' twap
from '../historical_tape_90d/catalog.parquet'
where symbol='BTC' and interval_mins in (15,60) and official_winner in ('Up','Down')
qualify row_number() over(partition by iv,ws order by twap desc,cid)=1;
copy (select * from windows order by iv,ws) to 'windows.csv' (header);
create temp table anchors as
select (ts_ms//60000+1)*60 ws,avg(btc_mid) average_px,arg_max(btc_mid,ts_ms) last_px
from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%15=14 group by all having count(btc_mid)=60;
create temp table intel as
select ts_ms//1000 stamp,spot_ofi_5m spot_flow,perp_ofi_5m perp_flow,btc_ret_5m_bps r5,
       spot_rv_60m_bps rv,dvol_1m_bps dv,
       1e4*ln(spot_close / lag(spot_close,15) over(order by ts_ms)) r15,
       1e4*ln(perp_close / lag(perp_close,5) over(order by ts_ms)) p5
from '../historical_tape_90d/intel.parquet' where symbol='BTC';
-- Each minute has six independent evaluation times, from :05 to :55.
create temp table book as
select condition_id cid,t_rel::int t,btc_mid mid,up_ask ua,up_bid ub,dn_ask da,dn_bid db,
       up_ask_sz uq,dn_ask_sz dq,ts_ms-last_book_change_ms age
from '../historical_tape_90d/tape/dt=*.parquet'
where interval_mins in (15,60) and t_rel::int%10 in (4,5,6,7,0)
  and t_rel>=if(interval_mins=15,90,1140);
create temp table samples as
with ordered as (
select w.*,b.t, b.age, b.ua,b.ub,b.da,b.db,b.uq,b.dq,
    lag(b.mid) over seq spot, lag(b.mid,16) over seq prev30,
    lag(b.ua,15) over seq prev_ua,lag(b.da,15) over seq prev_da,
    lead(b.ua) over seq ua1,lead(b.da) over seq da1,
    lead(b.uq) over seq uq1,lead(b.dq) over seq dq1,
    lead(b.ua,2) over seq ua2,lead(b.da,2) over seq da2,
    lead(b.uq,2) over seq uq2,lead(b.dq,2) over seq dq2,
    lead(b.ua,3) over seq ua5,lead(b.da,3) over seq da5,
    lead(b.uq,3) over seq uq5,lead(b.dq,3) over seq dq5,
    lag(t,16) over seq tprev, lead(t,3) over seq t5, lead(t,2) over seq t2
from book b join windows w using(cid)
window seq as (partition by b.cid order by b.t))
select * from ordered where t%10=5 and t>=if(iv=15,150,1200) and t<iv*60-if(iv=15,30,90);
select case when countif(tprev!=t-31 or t5!=t+5 or t2!=t+2 or tprev is null or t5 is null)>0 then error('irregular time grid') else count(*) end n from samples;
-- Last minute samples known by t-1. Never read a later underlying price.
create temp table partial as
select (ts_ms//900000)*900 ws,(ts_ms//1000)%900+1 elapsed,
  sum(btc_mid) over(partition by ts_ms//900000 order by ts_ms rows unbounded preceding) running
from '../historical_tape_90d/spot_1s.parquet' where ts_ms//1000%900>=840;
copy (
with x as (
select s.*,i.* exclude(stamp), 1e4*ln(spot/if(twap,average_px,last_px)) raw_distance,
       if(s.iv=15 and s.t>841,1e4*ln(((p.running+(901-s.t)*spot)/60)/average_px),
           1e4*ln(spot/if(twap,average_px,last_px))) distance,
       1e4*ln(spot/prev30) r30 from samples s join anchors using(ws)
join intel i on i.stamp=s.ws+(s.t//60)*60
left join partial p on p.ws=s.ws and p.elapsed=s.t-1)
select ws,iv,t,age,rv,dv,distance,raw_distance,r5,p5,r15,r30,spot_flow,perp_flow,ua+da pair_ask,
    if(distance>0,ua,da) ask,if(distance>0,ub,db) bid,if(distance>0,uq,dq) depth,
    if(distance>0,prev_ua,prev_da) prev,if(distance>0,ua1,da1) a1,if(distance>0,uq1,dq1) q1,
    if(distance>0,ua2,da2) a2,if(distance>0,uq2,dq2) q2,
    if(distance>0,ua5,da5) a5,if(distance>0,uq5,dq5) q5
from x order by iv,ws,t
) to 'tape.parquet' (format parquet,compression zstd);
