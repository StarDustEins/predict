-- Compare only paired, exchange-confirmed BTC paper windows.
-- The first full window opened 2026-12-12 13:15 UTC, after Turn started.
BEGIN READ ONLY;
WITH fills_by_slot AS (
    SELECT condition_id,strategy_id,min(signal_ask) AS signal_ask
    FROM fills
    WHERE mode='PAPER' AND strategy_id IN ('POLY-PAPER-RGMM5EDGE','POLY-PAPER-RGMM5TURN')
    GROUP BY condition_id,strategy_id
), windows AS (
    SELECT w.*,f.signal_ask,
           count(*) OVER (PARTITION BY w.condition_id,w.strategy_id) AS records
    FROM window_results w LEFT JOIN fills_by_slot f USING(condition_id,strategy_id)
    WHERE w.mode='PAPER' AND w.symbol='BTC' AND w.interval_mins=5
      AND w.strategy_id IN ('POLY-PAPER-RGMM5EDGE','POLY-PAPER-RGMM5TURN')
), paired AS (
    SELECT e.config_fingerprint AS edge_version,t.config_fingerprint AS turn_version,
           e.net_pnl AS edge_net,t.net_pnl AS turn_net,
           CASE
             WHEN coalesce(e.condition_id,t.condition_id)=
               '0x01a9bae6cd6ebda245cdbbf18a3cab3d22000000000000000000000000000000'
               THEN 'startup'
             WHEN e.records<>1 OR t.records<>1 THEN 'duplicate'
             WHEN e.id IS NULL OR t.id IS NULL THEN 'unpaired'
             WHEN least(e.settled_at_utc::timestamptz,t.settled_at_utc::timestamptz)
                    < timestamptz '2026-12-12 13:20:00+00' THEN 'startup'
             WHEN e.resolution_source IS NULL OR t.resolution_source IS NULL
               OR e.resolution_source NOT LIKE 'onchain!_%' ESCAPE '!'
               OR t.resolution_source NOT LIKE 'onchain!_%' ESCAPE '!'
               OR e.winner IS DISTINCT FROM t.winner OR e.winner IS NULL OR e.winner NOT IN ('Up','Down') THEN 'unconfirmed'
             WHEN e.total_cost=0 AND t.total_cost=0 THEN 'flat'
             WHEN t.total_cost=0 THEN 'edge_only'
             WHEN t.signal_ask IS NULL THEN 'unknown_signal'
             WHEN t.signal_ask<0.50 AND e.total_cost=0 THEN 'turn_discount_only'
             WHEN t.signal_ask<0.50 THEN 'discount_replaced_edge'
             WHEN e.total_cost=0 THEN 'turn_regular_only'
             ELSE 'both_regular'
           END AS bucket
    FROM (SELECT * FROM windows WHERE strategy_id='POLY-PAPER-RGMM5EDGE') e
    FULL JOIN (SELECT * FROM windows WHERE strategy_id='POLY-PAPER-RGMM5TURN') t USING(condition_id)
    WHERE greatest(e.settled_at_utc::timestamptz,t.settled_at_utc::timestamptz)
          >= timestamptz '2026-12-12 13:15:00+00'
)
SELECT bucket,edge_version,turn_version,count(*) AS windows,
       CASE WHEN bucket NOT IN ('duplicate','unpaired','unconfirmed','startup')
         THEN round(sum(turn_net-edge_net)::numeric,4) END AS paired_delta
FROM paired GROUP BY 1,2,3 ORDER BY 1,2,3;
COMMIT;
