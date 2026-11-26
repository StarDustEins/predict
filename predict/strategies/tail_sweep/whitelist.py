"""Objective data-source whitelist and anti-UMA-dispute filter for Tail Certainty Sweep.

Only markets backed by objective, unambiguous settlement sources (official macro economic
releases, deterministic sports box scores, exchange/oracle crypto expiry prices, or
explicitly user-approved slugs/domains) are forwarded to the terminal / Telegram for
one-click human confirmation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

#: 明确存在 UMA 预言机争议/异常的状态值
BLOCKED_UMA_STATUSES: frozenset[str] = frozenset(
    {
        "disputed",
        "proposed",
        "flagged",
        "pending_dispute",
        "challenge",
        "challenged",
    }
)

#: 容易引发 UMA 预言机扯皮的主观措辞（除非用户手动白名单豁免）
SUBJECTIVE_RED_FLAGS: tuple[str, ...] = (
    "consensus of credible reporting",
    "credible reporting",
    "at the sole discretion",
    "sole discretion",
    "widely reported",
    "publicly confirm",
    "publicly announce",
    "truth social",
    "twitter",
    "x post",
    "tweet",
    "say ",
    "mention ",
    "rumor",
    "gossip",
    "pop culture",
    "box office estimate",
)

#: 虽挂在官方主域名下但属于海运/地缘监测、易发生追溯修正的子域名与关键词
BLOCKED_SUBDOMAINS: tuple[str, ...] = ("portwatch.imf.org",)
NON_MACRO_RED_FLAGS: tuple[str, ...] = (
    "hormuz",
    "ships transit",
    "ship transit",
    "vessel transit",
    "tanker",
)

#: 官方客观数据源域名表（按类别划分）
OBJECTIVE_DOMAINS: dict[str, tuple[str, ...]] = {
    "macro_econ": (
        "bls.gov",
        "bea.gov",
        "federalreserve.gov",
        "census.gov",
        "treasury.gov",
        "dol.gov",
        "fred.stlouisfed.org",
        "ecb.europa.eu",
        "bankofengland.co.uk",
        "boj.or.jp",
        "ec.europa.eu",
        "cmegroup.com",
        "ismworld.org",
        "imf.org",
        "stats.gov.cn",
        "stat.go.jp",
        "ons.gov.uk",
        "destatis.de",
    ),
    "sports_official": (
        "nba.com",
        "wnba.com",
        "nfl.com",
        "mlb.com",
        "nhl.com",
        "espn.com",
        "ufc.com",
        "formula1.com",
        "fia.com",
        "fifa.com",
        "uefa.com",
        "premierleague.com",
        "laliga.com",
        "bundesliga.com",
        "legaseriea.it",
        "atptour.com",
        "wtatennis.com",
        "ncaa.com",
        "pgatour.com",
        "olympics.com",
        "iihf.com",
        "fiba.basketball",
        "worldrugby.org",
        "icc-cricket.com",
        "hltv.org",
        "lolesports.com",
    ),
    "crypto_expiry": (
        "binance.com",
        "coinbase.com",
        "kraken.com",
        "okx.com",
        "bybit.com",
        "deribit.com",
        "chain.link",
        "data.chain.link",
        "coingecko.com",
        "coinmarketcap.com",
        "pyth.network",
        "cfbenchmarks.com",
        "kaiko.com",
        "bitstamp.net",
    ),
    "weather_official": (
        "aviationweather.gov",
        "weather.gov",
        "noaa.gov",
        "wunderground.com",
        "metoffice.gov.uk",
    ),
}

#: 标签与文本辅助匹配规则
CATEGORY_TAGS: dict[str, frozenset[str]] = {
    "macro_econ": frozenset(
        {
            "economy",
            "economics",
            "macro",
            "fed",
            "fomc",
            "cpi",
            "inflation",
            "gdp",
            "jobs",
            "interest-rates",
            "central-banks",
            "economic-data",
            "finance",
        }
    ),
    "sports_official": frozenset(
        {
            "sports",
            "nba",
            "wnba",
            "nfl",
            "mlb",
            "nhl",
            "ufc",
            "mma",
            "f1",
            "formula-1",
            "soccer",
            "football",
            "tennis",
            "basketball",
            "baseball",
            "hockey",
            "golf",
            "boxing",
            "cricket",
            "esports",
            "premier-league",
            "champions-league",
            "la-liga",
            "serie-a",
            "bundesliga",
            "ncaa",
        }
    ),
    "crypto_expiry": frozenset(
        {
            "crypto-prices",
            "multi-strikes",
            "bitcoin",
            "ethereum",
            "solana",
            "xrp",
            "dogecoin",
            "bnb",
            "hype",
            "crypto",
        }
    ),
    "weather_official": frozenset(
        {
            "weather",
            "daily-temperature",
            "highest-temperature",
            "lowest-temperature",
            "temperature",
        }
    ),
}

_MACRO_RE = re.compile(
    r"\b(cpi|pce|gdp|nonfarm|payroll|unemployment|fomc|fed\s+rate|interest\s+rate|"
    r"rate\s+cut|rate\s+hike|bps|inflation|jobless\s+claims|ecb|boj|boe|ism|pmi)\b",
    re.IGNORECASE,
)
_CRYPTO_PRICE_RE = re.compile(
    r"\b(above|below|between|reach|hit|dip|close\s+above|close\s+below|settle\s+above|"
    r"price\s+of|greater\s+than|less\s+than)\b",
    re.IGNORECASE,
)
_SPORTS_RESULT_RE = re.compile(
    r"\b(win|beat|defeat|vs\.?|over/under|moneyline|spread|set\s+winner|"
    r"match\s+winner|game\s+\d+|fastest\s+lap|podium|grand\s+prix|championship)\b",
    re.IGNORECASE,
)

CATEGORY_LABELS: dict[str, str] = {
    "macro_econ": "官方经济数据",
    "sports_official": "明确体育赛果",
    "crypto_expiry": "加密到期价",
    "weather_official": "官方气象观测",
    "manual_whitelist": "人工白名单",
}


@dataclass
class UserWhitelist:
    """Persistent user-managed whitelist / blacklist for Tail Certainty Sweep."""

    approved_slugs: set[str] = field(default_factory=set)
    blocked_slugs: set[str] = field(default_factory=set)
    extra_domains: set[str] = field(default_factory=set)
    extra_categories: set[str] = field(default_factory=set)
    blocked_keywords: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: Path) -> UserWhitelist:
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        return cls(
            approved_slugs={str(s).strip().lower() for s in raw.get("approved_slugs", []) if s},
            blocked_slugs={str(s).strip().lower() for s in raw.get("blocked_slugs", []) if s},
            extra_domains={str(d).strip().lower() for d in raw.get("extra_domains", []) if d},
            extra_categories={str(c).strip().lower() for c in raw.get("extra_categories", []) if c},
            blocked_keywords={str(k).strip().lower() for k in raw.get("blocked_keywords", []) if k},
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "approved_slugs": sorted(self.approved_slugs),
            "blocked_slugs": sorted(self.blocked_slugs),
            "extra_domains": sorted(self.extra_domains),
            "extra_categories": sorted(self.extra_categories),
            "blocked_keywords": sorted(self.blocked_keywords),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "approved_slugs": sorted(self.approved_slugs),
            "blocked_slugs": sorted(self.blocked_slugs),
            "extra_domains": sorted(self.extra_domains),
            "extra_categories": sorted(self.extra_categories),
            "blocked_keywords": sorted(self.blocked_keywords),
        }


@dataclass(frozen=True, slots=True)
class WhitelistVerdict:
    """Result of evaluating a market against objective-source & anti-UMA guardrails."""

    allowed: bool
    category: str | None
    matched_domain: str | None
    reason: str
    warnings: tuple[str, ...] = ()


def extract_domain(url_or_text: str | None) -> str | None:
    """Extract normalized lowercase domain from a resolution source string."""
    if not url_or_text:
        return None
    text = str(url_or_text).strip()
    if not text:
        return None
    if "://" not in text and "." in text and " " not in text:
        text = "https://" + text
    parsed = urlparse(text)
    host = (parsed.hostname or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host or None


def _domain_matches(domain: str | None, candidates: tuple[str, ...] | set[str]) -> str | None:
    if not domain:
        return None
    for ref in candidates:
        ref_norm = ref.strip().lower()
        if ref_norm.startswith("www."):
            ref_norm = ref_norm[4:]
        if domain == ref_norm or domain.endswith("." + ref_norm):
            return ref_norm
    return None


def classify_market_source(
    *,
    event_slug: str,
    market_slug: str,
    event_title: str,
    question: str,
    description: str,
    resolution_source: str | None,
    uma_status: str | None,
    tags: list[str] | tuple[str, ...],
    allowed_categories: tuple[str, ...] | set[str],
    user_whitelist: UserWhitelist | None = None,
    require_resolution_source: bool = True,
) -> WhitelistVerdict:
    """Classify whether a market has an objective, unambiguous settlement source.

    Precedence:
    1. Blocked slug / blocked keyword / UMA dispute status -> hard reject.
    2. Explicit user ``approved_slugs`` -> allow (still surfaces warnings if any).
    3. Subjective red-flag wording -> reject (防 UMA 预言机扯皮).
    4. User ``extra_domains`` -> allow as ``manual_whitelist``.
    5. Built-in objective categories (``macro_econ``, ``sports_official``, ``crypto_expiry``,
       and optionally ``weather_official``) matched via official resolution domain or
       verified domain + structured category tag/pattern.
    """
    wl = user_whitelist or UserWhitelist()
    ev_slug_l = event_slug.strip().lower()
    mk_slug_l = market_slug.strip().lower()
    tag_set = {str(t).strip().lower() for t in tags if t}
    combined_text = f"{event_title}\n{question}\n{description}".lower()
    domain = extract_domain(resolution_source)

    # 1. Explicit user blacklist
    if mk_slug_l in wl.blocked_slugs or ev_slug_l in wl.blocked_slugs:
        return WhitelistVerdict(False, None, domain, "已在黑名单中")

    for kw in wl.blocked_keywords:
        if kw and kw in combined_text:
            return WhitelistVerdict(False, None, domain, f"命中排除关键词:{kw}")

    # 2. UMA dispute / active proposal check
    uma_norm = (uma_status or "").strip().lower()
    if uma_norm in BLOCKED_UMA_STATUSES:
        return WhitelistVerdict(False, None, domain, f"UMA 状态异常:{uma_norm}")

    warnings: list[str] = []
    if not resolution_source or not resolution_source.strip():
        warnings.append("Gamma 未提供 resolutionSource URL，请人工核对完整规则")

    # 3. Explicit user whitelist slug
    if mk_slug_l in wl.approved_slugs or ev_slug_l in wl.approved_slugs:
        return WhitelistVerdict(
            True,
            "manual_whitelist",
            domain,
            "命中人工白名单 slug",
            tuple(warnings),
        )

    # 4. Anti-UMA subjective wording check
    for phrase in SUBJECTIVE_RED_FLAGS:
        if phrase in combined_text:
            return WhitelistVerdict(
                False,
                None,
                domain,
                f"规则含主观表述({phrase})，防 UMA 争议",
            )

    if require_resolution_source and not domain:
        return WhitelistVerdict(False, None, None, "缺少可验证的官方 resolutionSource 域名")

    # 5. User extra trusted domains
    matched_extra = _domain_matches(domain, wl.extra_domains)
    if matched_extra:
        return WhitelistVerdict(
            True,
            "manual_whitelist",
            matched_extra,
            f"命中自定义官方域名({matched_extra})",
            tuple(warnings),
        )

    effective_cats = {c.strip().lower() for c in allowed_categories} | wl.extra_categories

    # 6. Check built-in objective categories
    # Priority A: direct official resolution domain match
    if domain and _domain_matches(domain, BLOCKED_SUBDOMAINS):
        return WhitelistVerdict(
            False,
            None,
            domain,
            f"排除非标准宏观子域({domain}，存在追溯修正风险)",
        )
    for cat in ("macro_econ", "sports_official", "crypto_expiry", "weather_official"):
        if cat not in effective_cats:
            continue
        matched = _domain_matches(domain, OBJECTIVE_DOMAINS[cat])
        if matched:
            if cat == "macro_econ" and any(kw in combined_text for kw in NON_MACRO_RED_FLAGS):
                return WhitelistVerdict(
                    False,
                    None,
                    matched,
                    "宏观白名单排除海运/地缘监测盘口（防追溯修正与非经济事件）",
                )
            # For crypto_expiry, require price/expiry phrasing so non-price crypto drama is excluded
            if cat == "crypto_expiry" and not _CRYPTO_PRICE_RE.search(f"{event_title} {question}"):
                return WhitelistVerdict(
                    False,
                    None,
                    matched,
                    "加密类盘口非明确到期价条件（防非价格事件争议）",
                )
            return WhitelistVerdict(
                True,
                cat,
                matched,
                f"客观官方源({CATEGORY_LABELS[cat]}:{matched})",
                tuple(warnings),
            )

    # Priority B: structured tag + strong deterministic pattern when resolution source is optional
    if not require_resolution_source:
        if (
            "macro_econ" in effective_cats
            and (tag_set & CATEGORY_TAGS["macro_econ"])
            and _MACRO_RE.search(f"{event_title} {question}")
        ):
            return WhitelistVerdict(
                True,
                "macro_econ",
                domain,
                "客观标签+宏观指标匹配",
                tuple(warnings),
            )
        if (
            "sports_official" in effective_cats
            and (tag_set & CATEGORY_TAGS["sports_official"])
            and _SPORTS_RESULT_RE.search(f"{event_title} {question}")
        ):
            return WhitelistVerdict(
                True,
                "sports_official",
                domain,
                "客观标签+体育赛果匹配",
                tuple(warnings),
            )
        if (
            "crypto_expiry" in effective_cats
            and (tag_set & CATEGORY_TAGS["crypto_expiry"])
            and _CRYPTO_PRICE_RE.search(f"{event_title} {question}")
        ):
            return WhitelistVerdict(
                True,
                "crypto_expiry",
                domain,
                "客观标签+加密到期价匹配",
                tuple(warnings),
            )

    return WhitelistVerdict(
        False,
        None,
        domain,
        f"非白名单客观数据源(domain={domain or 'none'})",
    )


def summarize_rules(description: str | None, max_chars: int = 240) -> str:
    """Collapse whitespace and return a readable single-paragraph rule snippet."""
    if not description:
        return "(无规则描述，请点击 Polymarket 链接核对原文)"
    cleaned = " ".join(str(description).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def parse_gamma_fee_schedule(market_raw: dict[str, Any]) -> tuple[float | None, int | None, bool]:
    """Parse ``(fee_rate, exponent, taker_only)`` safely from Gamma market JSON.

    Returns ``(0.0, 1, True)`` when ``feesEnabled`` is explicitly false.
    Returns ``(None, None, True)`` when fees are enabled but ``feeSchedule`` is missing/malformed
    so the caller rejects the market instead of assuming 0% fee.
    """
    fees_enabled = market_raw.get("feesEnabled")
    sched = market_raw.get("feeSchedule")
    if fees_enabled is False:
        return (0.0, 1, True)
    if not isinstance(sched, dict) or "rate" not in sched:
        if fees_enabled is True:
            return (None, None, True)
        # Some zero-fee legacy markets omit both feesEnabled and feeSchedule
        return (0.0, 1, True)
    try:
        rate = float(sched["rate"])
        exponent = int(sched.get("exponent", 1))
        taker_only = bool(sched.get("takerOnly", True))
    except (TypeError, ValueError):
        return (None, None, True)
    if rate < 0.0:
        return (None, None, True)
    return (rate, exponent, taker_only)
