import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.backtest_eth_first_entry import AUDIT_TS, read_fills, replay
from scripts.reactive_paper_service import _init_db


class TestEthFirstEntry(unittest.TestCase):
    def test_window_pairing_and_prefix(self):
        with TemporaryDirectory() as temp:
            db = Path(temp) / "paper.sqlite3"
            con = _init_db(db)
            start = int(AUDIT_TS // 900) * 900 + 900
            for i in range(3):
                ts = start + 900 * i
                con.execute(
                    """INSERT INTO windows(slug,symbol,horizon_min,start_epoch,end_epoch,
                       yes_token_id,no_token_id,taker_fee_rate,first_seen_at,up_won,resolved_at)
                       VALUES(?,'ETH',15,?,?,'a','b',0,'test',1,'2026-11-29T00:00:00Z')""",
                    (str(i), ts, ts + 900),
                )
                con.execute(
                    """INSERT INTO market_ticks(ts,slug,symbol,horizon_min,secs_to_end,
                       spot_now,p_bs_rt,p_mm_rt,p_model)
                       VALUES(?,?,'ETH',15,800,2000,.5,.5,.55)""",
                    (ts + 100, str(i)),
                )
            for slug, side, offset, settled in [
                ("0", "DOWN", 100, 1),
                ("0", "UP", 400, 1),
                ("2", "DOWN", 100, 0),
                ("2", "UP", 400, 1),
            ]:
                ts = start + 900 * int(slug) + offset
                con.execute(
                    """INSERT INTO taker_trades(slug,symbol,horizon_min,side,trigger_ts,
                       secs_to_end_entry,p_mm_entry,p_model_entry,ask_t0,ev_t0,fill_ts,
                       fill_px_1200ms,fill_shares,fill_cost_usd,hold_pnl_usd,up_won,settled,run_tag)
                       VALUES(?,'ETH',15,?,?,400,.55,.55,.5,.05,?,.5,20,10,?,1,?,'v3.2')""",
                    (slug, side, ts, ts + 1.2, 10 if side == "UP" else -10, settled),
                )
            con.commit()
            con.close()
            rows = read_fills(db)
            result = replay(rows)
            self.assertEqual(result.slug.unique().tolist(), ["0", "1"])
            self.assertTrue(result.period.eq("forward").all())
            self.assertEqual(result[result.policy == "first-hold"].pnl.tolist(), [-10, 0])
            self.assertEqual(result[result.policy == "baseline"].pnl.tolist(), [0, 0])
            self.assertTrue(replay(rows[rows.slug == "0"]).equals(result[result.slug == "0"]))
            rows.loc[rows.id == rows.id.min(), "hold_pnl_usd"] = 55
            with self.assertRaisesRegex(ValueError, "Settlement mismatch"):
                replay(rows)
