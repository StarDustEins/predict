-- Optional second pass after books.py. Only fill explicitly reconstructed hours.
create temp table bars as
select condition_id as cid, ts_ms//1000 as sec,
       cast(up_ask as double) as ua,cast(dn_ask as double) as da,
       cast(up_bid as double) as ub,cast(dn_bid as double) as db,
       cast(up_ask_sz as double) as uq,cast(dn_ask_sz as double) as dq,
       ts_ms-last_book_change_ms as age
from read_csv_auto('book4/*.csv', nullstr=['','nan','NaN']);
copy (
select * from 'features.csv' where iv=60
union all by name
select m.* exclude(ua,ub,da,db,age,uq,dq,ua1,da1,uq1,dq1,ua2,da2,uq2,dq2,ua5,da5,uq5,dq5),
       a.ua,a.ub,a.da,a.db,a.age,a.uq,a.dq,
       b.ua ua1,b.da da1,b.uq uq1,b.dq dq1,
       d.ua ua2,d.da da2,d.uq uq2,d.dq dq2,
       e.ua ua5,e.da da5,e.uq uq5,e.dq dq5
from 'features.csv' m
left join bars a on a.cid=m.cid and a.sec=m.stamp+30
left join bars b on b.cid=m.cid and b.sec=m.stamp+31
left join bars d on d.cid=m.cid and d.sec=m.stamp+32
left join bars e on e.cid=m.cid and e.sec=m.stamp+35
where m.iv=240
order by iv,ws,t
) to 'with_four.csv' (header);
