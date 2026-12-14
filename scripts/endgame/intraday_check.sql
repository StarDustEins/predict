-- Run alongside paths.parquet after intraday.sql.
set threads=4;
create temp view p as from 'paths.parquet';
create temp view m as from 'markets.csv';
select if(count(*)=0,'ok',error('odds or probability mismatch')) as consistency from p
where n<0 or wins_up>n or wins_up<0 or (n<30)<>(p_up is null)
or (n>=30 and abs(p_up*n-wins_up)>1e-8)
or abs(odds_up*break_up-1)>1e-9 or abs(odds_down*break_down-1)>1e-9
or (ua is null)<>(odds_up is null) or (da is null)<>(odds_down is null);
-- Independently count the eligible older windows for sampled forecast seconds.
with sample as (
 from p join m using(iv,ws)
 where is_new and r in (1,10,30,60,120,169,180,305,450,600,1800) and band is not null
), labels as (
 select a.iv,a.ws,a.t,a.n,a.wins_up,count(b.ws) past_n,
 countif((a.z>0)=(b.z>0) and b.won or (a.z>0)<>(b.z>0) and not b.won) past_wins
 from sample a left join (from p join m using(iv,ws)) b
 on a.iv=b.iv and a.t=b.t and a.band=b.band and b.ws<((a.ws//86400)-1)*86400
 group by all
)
select count(*) checks,if(countif(n<>past_n or coalesce(wins_up,0)<>past_wins)=0,
 'ok',error('forward leakage or count mismatch')) as recomputation from labels;
