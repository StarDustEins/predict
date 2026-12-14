-- Sample only the existing first signals. The simulator accesses decision and execution clocks separately.
set threads=4;
copy (
with events as (
 select * from 'alpha/signals.parquet' where not late
), marks as (
 select cid, t, up, k, t+k as clock
 from events cross join range(0,22) r(k)
)
select m.cid,m.t,m.k,if(m.up,b.up_ask,b.dn_ask) a,if(m.up,b.up_ask_sz,b.dn_ask_sz) q,
    if(m.up,b.up_bid,b.dn_bid) bid, b.up_ask+b.dn_ask pair_ask,
    b.ts_ms-b.last_book_change_ms age, b.btc_mid spot,
    b.up_bid>0 and b.up_bid<b.up_ask and b.up_ask<1 and
    b.dn_bid>0 and b.dn_bid<b.dn_ask and b.dn_ask<1 valid_both
from '../historical_tape_90d/tape/dt=*.parquet' b join marks m
on b.condition_id=m.cid and b.t_rel=m.clock
) to 'alpha/timing.parquet' (format parquet);
