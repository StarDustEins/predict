-- Run from data/research/intraday. Prices are fractional USDC per share.
set threads=5;
set memory_limit='5GB';
set timezone='UTC';
create temp table listings as
with refs as (
  select *,false is_new from '../endgame/slow/history/coverage.csv' where h=180
  union all select *,true from '../endgame/slow/new/coverage.csv' where h=180
), outcomes as (
  select *,false is_new from '../endgame/windows.csv'
  union all select *,true from '../endgame_new/verification/windows.csv'
), anchors as (
  select *,false is_new from '../endgame/context.csv'
  union all select *,true from '../endgame_new/verification/context.csv'
), vols as (
  select ts_ms//1000+60 ws,spot_rv_60m_bps rv,dvol_1m_bps dv,false is_new
  from '../historical_tape_90d/intel.parquet' where symbol='BTC'
  union all
  select ts_ms//1000+60,spot_rv_60m_bps,dvol_1m_bps,true
  from '../endgame_new/intel.parquet' where symbol='BTC'
)
select iv,ws,cid,is_new,won,proxy,
 case when vols.rv>=0 and vols.dv>=0 then greatest(2,0.75*vols.rv+0.25*vols.dv) end sigma
from refs join outcomes using(iv,ws,cid,is_new)
join anchors using(iv,ws,is_new) left join vols using(ws,is_new) where horizon=180;
select if(count(*)=count(distinct (iv,ws)), 'ok',error('duplicate listing')) as listings from listings;
copy (from listings order by iv,ws) to 'markets.csv' (header);

create temp table ticks as
with tape as (
 select *,false is_new from '../historical_tape_90d/tape/dt=*.parquet'
 union all select *,true from '../endgame_new/tape/dt=*.parquet'
)
select iv,ws,t_rel::int t,proxy,sigma,won,btc_mid,ts_ms-last_book_change_ms age_ms,
up_bid ub,up_ask ua,up_ask_sz uq,dn_bid db,dn_ask da,dn_ask_sz dq
from tape join listings on condition_id=cid and window_start_sec=ws and tape.is_new=listings.is_new
where t_rel>=0 and t_rel<iv*60 and ts_ms=(ws+t_rel)*1000;
select if(count(*)=0,'ok',error('missing seconds')) as grid from
(select iv,ws from listings left join ticks using(iv,ws) group by all
 having count(t)<>iv*60 or count(distinct t)<>iv*60);
-- At decision t, use a Binance close ending at t-1, never a future close.
-- End-of-window TWAP uses fixed seconds and holds the last observed spot flat.
create temp table features as
with observed as (
 select *,iv*60-t r,lag(btc_mid) over seq spot from ticks
 window seq as (partition by iv,ws order by t)
), frozen as (
 select * exclude(btc_mid),case when r>=59 then spot
 when count(spot) filter(where r<=58) over locked=59-r then (sum(spot) filter(where r<=58) over locked+(r+1)*spot)/60 end projected
 from observed window locked as (partition by iv,ws order by t rows unbounded preceding)
)
select * from frozen;
create temp table scored as
with distances as (
 select *,1e4*ln(projected/proxy)/sqrt(4+sigma*sigma*
     (case when r>=59 then r-39 else (r+1)^3/10800 end)/60) z
 from features
)
select iv,ws,t,r,age_ms,ub,ua,uq,db,da,dq,spot,projected,z,won,
case when z is null or z=0 then null
 when abs(z)<0.25 then 0 when abs(z)<0.5 then 1 when abs(z)<1 then 2
 when abs(z)<1.5 then 3 when abs(z)<2 then 4 else 5 end band
from distances;
drop table ticks;
drop table features;

-- One observation per historical market at the exact same elapsed second.
-- A whole UTC day is embargoed between history and the day of prediction.
copy (
with history as (
 select *,count(band) over past n,
 countif((z>0)=won and band is not null) over past hits
 from scored window past as (partition by iv,t,band order by ws//86400
     range between unbounded preceding and 2 preceding)
), aligned as (
 select * exclude(won,hits),case when n>0 then if(z>0,hits,n-hits) end wins_up,
 if(iv=15,.05::double,.01::double) k
 from history
)
select * exclude(k),case when n>=30 then wins_up/n end p_up,
 ua*(1+k*(1-ua)) break_up,da*(1+k*(1-da)) break_down,
 1/nullif(ua*(1+k*(1-ua)),0) odds_up,1/nullif(da*(1+k*(1-da)),0) odds_down
from aligned order by iv,ws,t
) to 'paths.parquet' (format parquet,compression zstd);
select iv,count(distinct ws),count(*),count(p_up),count(ua),count(da) from 'paths.parquet' group by all;

-- At a fixed time and price, count each market once per direction. Descriptive (all dates).
copy (
 with sides as (
   select iv,t,r,ws,won as hit,'Up' side_name,ua ask,uq depth,age_ms,
          break_up hurdle,odds_up odds,p_up forecast
   from 'paths.parquet' join listings using(iv,ws)
   union all
   select iv,t,r,ws,not won,'Down',da,dq,age_ms,break_down,odds_down,1-p_up
   from 'paths.parquet' join listings using(iv,ws)
 )
 select iv,t,r,side_name,floor(ask*20+1e-9)*5 as lower_cents,
 count(*) markets,countif(hit) wins,avg(hit::int) win_rate,
 avg(ask) mean_ask,avg(odds) mean_decimal_odds,avg(hurdle) break_even,
 avg(hit::int-hurdle) realized_per_share,count(forecast) n_estimates,
 avg(forecast) mean_estimate
 from sides where (t%60=0 or r in (10,30,90,150) or t=iv*30)
 and ask>0 and ask<1 and depth>=5 and age_ms between 0 and 3000
 group by all order by iv,t,side_name,lower_cents
) to 'by_price.csv' (header);

-- Same eligible observation set for both probability estimates.
copy (
 select iv,t,r,count(*) markets,avg((p_up-won::int)^2) brier_history,
 avg(((ua+ub)/2-won::int)^2) brier_book,
 avg(ua-ub) spread,avg(p_up) mean_p,avg(won::int) actual
 from 'paths.parquet' join listings using(iv,ws)
 where (t%60=0 or r in (10,30,90,150) or t=iv*30) and p_up is not null
 and age_ms between 0 and 3000 and ub>0 and ua>ub and ua<1
 group by all order by iv,t
) to 'validation.csv' (header);
copy (
 select iv,ws,t,r,age_ms,ub,ua,uq,db,da,dq,spot,z,n,wins_up,p_up,
 1-p_up p_down,break_up,break_down,odds_up,odds_down
 from 'paths.parquet' join listings using(iv,ws) where is_new order by iv,ws,t
) to 'recent.csv.gz' (header,compression gzip);

-- Descriptive event table. Keep the quoted side unchanged across the three timestamps.
copy (
 with both_sides as (
 select a.iv,a.ws,a.t,a.r,a.won,u.side_name,u.is_up,
 if(u.is_up,a.ua,a.da) ask,if(u.is_up,a.uq,a.dq) depth,
 if(u.is_up,a.break_up,a.break_down) hurdle,
 if(u.is_up,a.odds_up,a.odds_down) odds,
 if(u.is_up,b.ua,b.da) prev_ask,
 if(c.age_ms between 0 and 3000,if(u.is_up,c.ua,c.da),null) next_ask,
 if(c.age_ms between 0 and 3000,if(u.is_up,c.odds_up,c.odds_down),null) next_odds
 from (select * from 'paths.parquet' join listings using(iv,ws)
 where t>=30 and (t%60=0 or t=iv*30 or r in (10,30,90,150))
 and age_ms between 0 and 3000) a
 join 'paths.parquet' b on b.iv=a.iv and b.ws=a.ws and b.t=a.t-30
 left join 'paths.parquet' c on c.iv=a.iv and c.ws=a.ws and c.t=a.t+30
 cross join (values ('Up',true),('Down',false)) u(side_name,is_up)
 where b.age_ms between 0 and 3000
 ), grouped as (
 select *,floor(ask*20+1e-9)*5 lower_cents,
 case when ask-prev_ask>=.019999 then 'rise'
      when ask-prev_ask<=-.019999 then 'fall' else 'flat' end path_30s
 from both_sides where depth>=5 and ask between .55 and .999 and prev_ask>0
 )
 select iv,t,r,lower_cents,path_30s,count(*) markets,countif(won=is_up) wins,
 avg((won=is_up)::int) win_rate,avg(ask) mean_ask,avg(hurdle) break_even,
 avg(odds) mean_odds,count(next_ask) future_quotes,median(next_ask-ask) median_ask_change_30s,
 median(next_odds-odds) median_odds_change_30s
 from grouped group by all order by iv,t,lower_cents,path_30s
) to 'transitions.csv' (header);
