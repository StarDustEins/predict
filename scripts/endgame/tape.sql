-- Run under data/research/endgame. One row per decision second, no backfill.
set threads=4;
create temp table markets as
select window_start_sec ws, interval_mins iv, condition_id cid, official_winner='Up' won
from '../historical_tape_90d/catalog.parquet'
where symbol='BTC' and interval_mins in (15,60) and official_winner in ('Up','Down')
and slug like 'btc-updown-%'
qualify row_number() over(partition by iv,ws order by cid)=1;
copy (from markets order by iv,ws) to 'windows.csv' (header);

-- Each spot row is a close at HH:MM:SS.999. stamp is the next whole second.
create temp table anchors as
select (ts_ms//60000+1)*60 stamp,avg(btc_mid) mean_px
from '../historical_tape_90d/spot_1s.parquet'
where ts_ms//60000%5=4 group by all
having count(btc_mid)=60 and count(distinct ts_ms)=60;

copy (
select ws,iv,horizon,a.mean_px proxy,f.mean_px recent,spot_rv_60m_bps rv,dvol_1m_bps dv
from (select *,180 horizon from markets union all select *,600 from markets where iv=60)
left join anchors a on a.stamp=ws
left join anchors f on f.stamp=ws+iv*60-if(horizon=600,900,300)
left join '../historical_tape_90d/intel.parquet' i
on i.ts_ms=(ws+iv*60-horizon-60)*1000 and i.symbol='BTC'
order by iv,ws
) to 'context.csv' (header);

create temp table ticks as
select iv,ws,iv*60-t_rel::int r,btc_mid spot,
ts_ms-last_book_change_ms age,up_bid ub,up_ask ua,up_ask_sz uq,
dn_bid db,dn_ask da,dn_ask_sz dq
from '../historical_tape_90d/tape/dt=*.parquet' b
join markets on b.condition_id=cid and b.window_start_sec=ws
where t_rel between iv*60-if(iv=60,721,301) and iv*60-1;
select if(count(*)=0,'ok',error('duplicate timestamps')) as grid
from (select ws,iv from ticks group by all having count(*)<>count(distinct r));
copy (from ticks order by iv,ws,r desc) to 'ticks.csv.gz' (header,compression gzip);

copy (from anchors where stamp%900=0 order by stamp) to 'final_proxy.csv' (header);
