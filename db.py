"""
db.py
Stores each prediction the moment it's first made, then reconciles it
against the real result once the match finishes — this is what powers the
Track Record tab.

IMPORTANT — why this can't just be a local file: Render's free tier wipes
the local filesystem on every restart and every redeploy. A SQLite file
would silently lose your entire prediction history the next time you push
a code change. For anything actually deployed, set DATABASE_URL to a real
Postgres connection string.

Free, persistent option: create a project at supabase.com (free tier),
copy the connection string from Project Settings > Database, and set it as
the DATABASE_URL environment variable on Render. Without DATABASE_URL set,
this falls back to a local SQLite file — fine for testing on your own
machine, not fine for the deployed app.
"""

import os
import logging
from datetime import datetime, timezone
from sqlalchemy import (
    create_engine, inspect, text, MetaData, Table, Column, Integer, String, Float, Boolean,
    DateTime, JSON, select, and_, insert, update, delete,
)

log = logging.getLogger("db")

# Which generation of the prediction model wrote a track-record row. Bump this
# whenever a change alters what the model predicts (not for UI/infra changes),
# so accuracy and calibration are only ever judged against rows produced by the
# model currently running — older rows stay in the table for comparison but are
# never mixed in. Rows written before versioning existed have model_version
# NULL and count as version 1.
#   1: original Dixon-Coles (no league baseline / home-advantage term)
#   2: Dixon-Coles with league-wide baseline goal rates (mu_home / mu_away)
CURRENT_MODEL_VERSION = 2

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///matchday_local.db")
# Some providers (including Render's own Postgres, and some Supabase
# connection-string variants) hand out URLs starting with "postgres" rather
# than "postgresql" — SQLAlchemy dropped the "postgres" dialect alias, so
# "postgres://..." and "postgres+psycopg://..." both need the "postgresql"
# form or SQLAlchemy raises a dialect-loading error at engine creation time.
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)
elif DATABASE_URL.startswith("postgres+"):
    DATABASE_URL = DATABASE_URL.replace("postgres+", "postgresql+", 1)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
metadata = MetaData()

team_adjustments = Table(
    "team_adjustments", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league", String, nullable=False),
    Column("team", String, nullable=False),
    Column("goal_multiplier", Float, nullable=False),  # e.g. 0.8 = "missing a key attacker"
    Column("note", String, nullable=True),
    Column("set_at", DateTime),
)

push_subscriptions = Table(
    "push_subscriptions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("endpoint", String, nullable=False, unique=True),
    Column("p256dh", String, nullable=False),
    Column("auth", String, nullable=False),
    Column("created_at", DateTime),
)

predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league", String, nullable=False),
    Column("home", String, nullable=False),
    Column("away", String, nullable=False),
    Column("match_date", String, nullable=False),
    Column("predicted_home_win", Float),
    Column("predicted_draw", Float),
    Column("predicted_away_win", Float),
    Column("predicted_score_home", Integer),
    Column("predicted_score_away", Integer),
    Column("value_bet_market", String, nullable=True),
    Column("value_bet_odds", Float, nullable=True),
    Column("value_bet_edge", Float, nullable=True),
    # The "what to play" hint shown on the fixture card (engine.generate_hint),
    # frozen at recording time just like everything else above — so the Hint
    # Accuracy tab grades the tip as it was actually shown, not a version
    # recomputed with hindsight. hint_side is a normalized grading key
    # ("Home"/"Away"/"HomeOrDraw"/"AwayOrDraw"/"BTTS_YES"/"BTTS_NO") derived
    # from market+selection at record time, so grading never has to re-parse
    # a free-text selection string like "Arsenal or Draw". Null on fixtures
    # where no hint cleared its confidence bar.
    Column("hint_market", String, nullable=True),
    Column("hint_selection", String, nullable=True),
    Column("hint_side", String, nullable=True),
    Column("hint_confidence", Float, nullable=True),
    Column("actual_home_goals", Integer, nullable=True),
    Column("actual_away_goals", Integer, nullable=True),
    Column("resolved", Boolean, default=False),
    Column("recorded_at", DateTime),
    # See CURRENT_MODEL_VERSION above. NULL = written before versioning (v1).
    Column("model_version", Integer, nullable=True),
)

# --- Fast-read cache for the frontend ---
# This is NOT the track-record history above — it's a disposable snapshot of
# "the current upcoming fixtures and their predictions", fully replaced on
# every refresh. Its only job is to let the frontend (or anyone else) read
# already-computed predictions straight out of Postgres in milliseconds,
# instead of waiting for a cold-started server to fit the model first. See
# refresh_cache.py and engine.py for who writes it.
cached_fixtures = Table(
    "cached_fixtures", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league", String, nullable=False),
    Column("home", String, nullable=False),
    Column("away", String, nullable=False),
    Column("match_date", String, nullable=False),
    Column("home_crest", String, nullable=True),
    Column("away_crest", String, nullable=True),
    Column("home_win", Float),
    Column("draw", Float),
    Column("away_win", Float),
    Column("predicted_score_home", Integer),
    Column("predicted_score_away", Integer),
    Column("over_2_5", Float),
    Column("btts_yes", Float),
    Column("goals_markets", JSON, nullable=True),
    Column("value_bets", JSON),
    Column("hint", JSON),
    Column("alternative_hint", JSON),
    Column("updated_at", DateTime),
)

# One row per league: when it was last (re)computed and how many fixtures
# came out of that run. The frontend uses this to show "updated Xm ago"
# and to tell "still loading" apart from "genuinely no fixtures this week".
refresh_meta = Table(
    "refresh_meta", metadata,
    Column("league", String, primary_key=True),
    Column("fitted_at", DateTime),
    Column("fixture_count", Integer),
)

# League table, straight from football-data.org — not derived from
# anything the prediction model computes, just a display convenience.
# Same wholesale-replace pattern as cached_fixtures: a table is always the
# complete current picture, never something to merge row-by-row.
standings = Table(
    "standings", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league", String, nullable=False),
    Column("position", Integer),
    Column("team", String, nullable=False),
    Column("crest", String, nullable=True),
    Column("played", Integer),
    Column("won", Integer),
    Column("drawn", Integer),
    Column("lost", Integer),
    Column("goals_for", Integer),
    Column("goals_against", Integer),
    Column("goal_difference", Integer),
    Column("points", Integer),
    Column("updated_at", DateTime),
)

# Last-fetched bookmaker odds, per league. The Odds API's free tier is
# credit-limited, so engine.py only re-fetches a league's odds when this
# copy is older than ODDS_MAX_AGE_HOURS and otherwise reuses it — which
# also keeps value bets and the market blend present on the runs in
# between (the cached_fixtures table is fully rewritten every refresh, so
# without a stored copy those runs would silently lose them).
# odds_fetch_meta records WHEN each league was last fetched, separately,
# so a league with no upcoming events (zero rows) still counts as fetched.
odds_cache = Table(
    "odds_cache", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league", String, nullable=False),
    Column("home_team", String, nullable=False),
    Column("away_team", String, nullable=False),
    Column("home_odds", Float),
    Column("draw_odds", Float),
    Column("away_odds", Float),
    Column("bookmaker", String, nullable=True),
)

odds_fetch_meta = Table(
    "odds_fetch_meta", metadata,
    Column("league", String, primary_key=True),
    Column("fetched_at", DateTime),  # naive UTC
)

metadata.create_all(engine)


def add_missing_columns(eng=None):
    """metadata.create_all() only creates tables that don't exist yet — it never
    adds a new column to a table that already does. That bit us once already
    (the Hint Accuracy tab erroring on `predictions.hint_market` because the
    live table predates it), so this closes the gap: any column declared above
    but missing from the live table is added with ALTER TABLE, at startup, on
    every run. Nullable columns only — adding a NOT NULL column to a table with
    existing rows can't be done safely automatically. Failures are logged and
    skipped, never fatal."""
    eng = eng or engine
    try:
        insp = inspect(eng)
        existing_tables = set(insp.get_table_names())
        for table in metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in have:
                    continue
                if not col.nullable and not col.primary_key:
                    log.warning(f"Not auto-adding NOT NULL column {table.name}.{col.name}; add it manually")
                    continue
                prep = eng.dialect.identifier_preparer
                ddl = (f"ALTER TABLE {prep.quote(table.name)} ADD COLUMN "
                       f"{prep.quote(col.name)} {col.type.compile(dialect=eng.dialect)}")
                try:
                    with eng.begin() as conn:
                        conn.execute(text(ddl))
                    log.info(f"Added missing column {table.name}.{col.name}")
                except Exception as e:
                    log.warning(f"Could not add column {table.name}.{col.name}: {e}")
    except Exception as e:
        log.warning(f"Column check skipped: {e}")


add_missing_columns()


def replace_cached_fixtures(league: str, predictions: list, fitted_at: str):
    """
    Wholesale replace of one league's cached fixture slate — simpler and
    safer than a row-by-row upsert here, because the *set* of upcoming
    fixtures itself changes between refreshes (a match drops off the list
    once it's kicked off, a new one appears as it enters the fetch window).
    A partial upsert would leave stale rows behind for fixtures that have
    since left the window; delete-then-reinsert can't.
    """
    with engine.begin() as conn:
        conn.execute(delete(cached_fixtures).where(cached_fixtures.c.league == league))
        if predictions:
            conn.execute(insert(cached_fixtures), [
                {
                    "league": league, "home": p["home"], "away": p["away"],
                    "match_date": p["date"], "home_crest": p.get("home_crest"),
                    "away_crest": p.get("away_crest"), "home_win": p["home_win"],
                    "draw": p["draw"], "away_win": p["away_win"],
                    "predicted_score_home": p["predicted_score"][0],
                    "predicted_score_away": p["predicted_score"][1],
                    "over_2_5": p["over_2_5"], "btts_yes": p["btts_yes"],
                    "goals_markets": p.get("goals_markets"),
                    "value_bets": p["value_bets"], "hint": p["hint"],
                    "alternative_hint": p["alternative_hint"],
                    "updated_at": datetime.now(timezone.utc),
                }
                for p in predictions
            ])
        exists = conn.execute(
            select(refresh_meta.c.league).where(refresh_meta.c.league == league)
        ).first()
        fitted_at_dt = datetime.fromisoformat(fitted_at.replace("Z", "+00:00")) if isinstance(fitted_at, str) else fitted_at
        if exists:
            conn.execute(
                update(refresh_meta).where(refresh_meta.c.league == league)
                .values(fitted_at=fitted_at_dt, fixture_count=len(predictions))
            )
        else:
            conn.execute(insert(refresh_meta).values(
                league=league, fitted_at=fitted_at_dt, fixture_count=len(predictions)
            ))


def replace_odds_cache(league: str, quotes: list):
    """quotes: list of dicts with home_team/away_team/home_odds/draw_odds/
    away_odds/bookmaker. Wholesale replace, and stamps the fetch time even
    when `quotes` is empty."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with engine.begin() as conn:
        conn.execute(delete(odds_cache).where(odds_cache.c.league == league))
        if quotes:
            conn.execute(insert(odds_cache), [
                {"league": league, "home_team": q["home_team"], "away_team": q["away_team"],
                 "home_odds": q["home_odds"], "draw_odds": q["draw_odds"],
                 "away_odds": q["away_odds"], "bookmaker": q.get("bookmaker")}
                for q in quotes
            ])
        exists = conn.execute(
            select(odds_fetch_meta.c.league).where(odds_fetch_meta.c.league == league)
        ).first()
        if exists:
            conn.execute(update(odds_fetch_meta).where(odds_fetch_meta.c.league == league)
                         .values(fetched_at=now))
        else:
            conn.execute(insert(odds_fetch_meta).values(league=league, fetched_at=now))


def get_odds_cache(league: str):
    """Returns (quotes, fetched_at): quotes as a list of dicts, fetched_at as
    a naive-UTC datetime or None if this league's odds were never fetched."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(odds_cache).where(odds_cache.c.league == league)
        ).mappings().all()
        meta = conn.execute(
            select(odds_fetch_meta.c.fetched_at).where(odds_fetch_meta.c.league == league)
        ).first()
    return [dict(r) for r in rows], (meta[0] if meta else None)


def replace_standings(league: str, rows: list):
    """Wholesale replace of one league's table — see replace_cached_fixtures
    for why delete-then-reinsert beats a row-by-row upsert here too."""
    with engine.begin() as conn:
        conn.execute(delete(standings).where(standings.c.league == league))
        if rows:
            conn.execute(insert(standings), [
                {
                    "league": league, "position": r["position"], "team": r["team"],
                    "crest": r.get("crest"), "played": r["played"], "won": r["won"],
                    "drawn": r["drawn"], "lost": r["lost"],
                    "goals_for": r["goals_for"], "goals_against": r["goals_against"],
                    "goal_difference": r["goal_difference"], "points": r["points"],
                    "updated_at": datetime.now(timezone.utc),
                }
                for r in rows
            ])


def get_standings(league: str) -> list:
    """Local-dev/testing convenience — the deployed frontend reads this same
    table directly via the Supabase client instead of going through Python."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(standings).where(standings.c.league == league)
            .order_by(standings.c.position.asc())
        ).mappings().all()
    return [dict(r) for r in rows]


def get_cached_fixtures(league: str) -> list:
    """Local-dev/testing convenience — the deployed frontend reads this same
    table directly via the Supabase client instead of going through Python."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(cached_fixtures).where(cached_fixtures.c.league == league)
            .order_by(cached_fixtures.c.match_date)
        ).mappings().all()
    return [dict(r) for r in rows]


def record_prediction(league: str, home: str, away: str, match_date: str, pred: dict,
                       value_bet: dict = None, hint: dict = None) -> bool:
    """Insert a prediction only if this exact fixture hasn't been recorded
    yet. This is what keeps the track record honest — once stored, a later
    refresh must never overwrite it, or the app could quietly 're-predict'
    with hindsight as kickoff approaches. Returns True if this call actually
    inserted a new row (used to decide whether to fire a push notification —
    without this check, every 6-hour refresh would re-notify for the same
    value bet).

    One deliberate exception: when the model itself has been upgraded
    (CURRENT_MODEL_VERSION went up), a stored row from an OLDER model for a
    match that hasn't kicked off yet is replaced with the new model's
    prediction and re-tagged. That uses no hindsight (kickoff hasn't happened),
    and without it every fixture already on the schedule when the model changed
    would be graded as the old model, leaving the version-filtered Track Record
    empty until fixtures first seen after the upgrade have been played. A row
    for a match that has already started, or that is resolved, is never touched,
    and an upgrade returns False so it doesn't re-fire push notifications."""
    values = dict(
        predicted_home_win=pred["home_win"], predicted_draw=pred["draw"],
        predicted_away_win=pred["away_win"],
        predicted_score_home=pred["most_likely_score"][0],
        predicted_score_away=pred["most_likely_score"][1],
        value_bet_market=value_bet["market"] if value_bet else None,
        value_bet_odds=value_bet["odds"] if value_bet else None,
        value_bet_edge=value_bet["edge"] if value_bet else None,
        hint_market=hint["market"] if hint else None,
        hint_selection=hint["selection"] if hint else None,
        hint_side=hint.get("side") if hint else None,
        hint_confidence=hint["confidence"] if hint else None,
        model_version=CURRENT_MODEL_VERSION,
    )
    with engine.begin() as conn:
        exists = conn.execute(
            select(predictions.c.id, predictions.c.model_version, predictions.c.resolved).where(and_(
                predictions.c.league == league,
                predictions.c.home == home,
                predictions.c.away == away,
                predictions.c.match_date == match_date,
            ))
        ).first()
        if exists:
            row_id, row_version, row_resolved = exists
            if (not row_resolved and (row_version or 1) < CURRENT_MODEL_VERSION
                    and _kickoff_is_in_future(match_date)):
                conn.execute(update(predictions).where(predictions.c.id == row_id).values(
                    **values, recorded_at=datetime.now(timezone.utc)))
            return False
        conn.execute(insert(predictions).values(
            league=league, home=home, away=away, match_date=match_date,
            **values, resolved=False, recorded_at=datetime.now(timezone.utc),
        ))
        return True


def _kickoff_is_in_future(match_date: str) -> bool:
    try:
        kickoff = datetime.fromisoformat(match_date.replace("Z", "+00:00"))
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        return kickoff > datetime.now(timezone.utc)
    except Exception:
        return False   # can't tell -> leave the stored row alone


def resolve_predictions(league: str, finished_matches: list):
    """Match finished results back to stored predictions and fill in what
    actually happened. finished_matches: Match objects with goals set."""
    with engine.begin() as conn:
        for m in finished_matches:
            conn.execute(
                update(predictions)
                .where(and_(
                    predictions.c.league == league,
                    predictions.c.home == m.home,
                    predictions.c.away == m.away,
                    predictions.c.match_date == m.date,
                    predictions.c.resolved == False,  # noqa: E712
                ))
                .values(actual_home_goals=m.home_goals, actual_away_goals=m.away_goals, resolved=True)
            )


def get_track_record(league: str, limit: int = 100,
                      model_version: int = CURRENT_MODEL_VERSION) -> list:
    """Resolved predictions for one league, newest first — by default only
    those written by the model generation currently running (see
    CURRENT_MODEL_VERSION); pass model_version=None for every version."""
    query = select(predictions).where(and_(
        predictions.c.league == league,
        predictions.c.resolved == True,  # noqa: E712
    ))
    query = _filter_model_version(query, model_version)
    with engine.begin() as conn:
        rows = conn.execute(
            query.order_by(predictions.c.match_date.desc()).limit(limit)
        ).mappings().all()
    return [dict(r) for r in rows]


def get_hint_track_record(league: str, limit: int = 100,
                           model_version: int = CURRENT_MODEL_VERSION) -> list:
    """Same resolved-fixtures table as get_track_record(), but only the rows
    where a hint actually fired — this is what the Hint Accuracy tab reads.
    Current model generation only by default (see get_track_record)."""
    query = select(predictions).where(and_(
        predictions.c.league == league,
        predictions.c.resolved == True,  # noqa: E712
        predictions.c.hint_market.isnot(None),
    ))
    query = _filter_model_version(query, model_version)
    with engine.begin() as conn:
        rows = conn.execute(
            query.order_by(predictions.c.match_date.desc()).limit(limit)
        ).mappings().all()
    return [dict(r) for r in rows]


def _hint_hit(hint_side: str, actual: str, btts_actual: bool):
    """Grades one resolved row's hint against what actually happened.
    Returns None (ungraded, not wrong) for a row with no recognized side —
    e.g. a prediction recorded before hint_side existed — so it's excluded
    from the count rather than silently scored as a miss."""
    if hint_side == "Home":
        return actual == "Home"
    if hint_side == "Away":
        return actual == "Away"
    if hint_side == "HomeOrDraw":
        return actual in ("Home", "Draw")
    if hint_side == "AwayOrDraw":
        return actual in ("Away", "Draw")
    if hint_side == "BTTS_YES":
        return btts_actual
    if hint_side == "BTTS_NO":
        return not btts_actual
    return None


def summarize_hint_track_record(rows: list) -> dict:
    """
    Unlike summarize_track_record() (which grades the single highest-
    probability outcome, always), this grades the actual "what to play" tip
    that was shown — and reports accuracy per market separately rather than
    one blended number, because Straight Win, Win or Draw, and BTTS have
    very different natural hit rates (Win or Draw covers more outcomes, so
    it SHOULD hit more often — mixing them into one accuracy figure would
    just be misleading, not more informative). See generate_hint()'s
    docstring for the same reasoning applied to how hints are chosen.
    """
    by_market: dict = {}
    overall_hits = 0
    graded = 0
    for r in rows:
        hg, ag = r["actual_home_goals"], r["actual_away_goals"]
        actual = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        btts_actual = hg > 0 and ag > 0
        hit = _hint_hit(r.get("hint_side"), actual, btts_actual)
        if hit is None:
            continue
        graded += 1
        if hit:
            overall_hits += 1
        m = by_market.setdefault(r["hint_market"], {"correct": 0, "total": 0})
        m["total"] += 1
        if hit:
            m["correct"] += 1
    return {
        "count": graded,
        "accuracy": round(overall_hits / graded, 3) if graded else None,
        "by_market": {
            market: {"count": m["total"], "accuracy": round(m["correct"] / m["total"], 3)}
            for market, m in by_market.items()
        },
    }


def set_team_adjustment(league: str, team: str, goal_multiplier: float, note: str = None):
    """Manual override for when you know something the model doesn't —
    e.g. a star striker is injured. Replaces any existing adjustment for
    this team in this league rather than stacking multiple."""
    with engine.begin() as conn:
        conn.execute(delete_adjustment_stmt(league, team))
        conn.execute(insert(team_adjustments).values(
            league=league, team=team, goal_multiplier=goal_multiplier,
            note=note, set_at=datetime.now(timezone.utc),
        ))


def delete_adjustment_stmt(league: str, team: str):
    from sqlalchemy import delete
    return delete(team_adjustments).where(and_(
        team_adjustments.c.league == league, team_adjustments.c.team == team,
    ))


def clear_team_adjustment(league: str, team: str):
    with engine.begin() as conn:
        conn.execute(delete_adjustment_stmt(league, team))


def get_team_adjustments(league: str) -> dict:
    """Returns {team_name: goal_multiplier} for quick lookup during prediction."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(team_adjustments.c.team, team_adjustments.c.goal_multiplier)
            .where(team_adjustments.c.league == league)
        ).all()
    return {r.team: r.goal_multiplier for r in rows}


def save_push_subscription(endpoint: str, p256dh: str, auth: str):
    with engine.begin() as conn:
        existing = conn.execute(
            select(push_subscriptions.c.id).where(push_subscriptions.c.endpoint == endpoint)
        ).first()
        if existing:
            return  # already subscribed, nothing to do
        conn.execute(insert(push_subscriptions).values(
            endpoint=endpoint, p256dh=p256dh, auth=auth,
            created_at=datetime.now(timezone.utc),
        ))


def get_push_subscriptions() -> list:
    with engine.begin() as conn:
        rows = conn.execute(select(push_subscriptions)).mappings().all()
    return [dict(r) for r in rows]


def remove_push_subscription(endpoint: str):
    from sqlalchemy import delete
    with engine.begin() as conn:
        conn.execute(delete(push_subscriptions).where(push_subscriptions.c.endpoint == endpoint))


def _filter_model_version(query, model_version):
    if model_version is None:
        return query
    if model_version == 1:
        return query.where((predictions.c.model_version == 1) | (predictions.c.model_version.is_(None)))
    return query.where(predictions.c.model_version == model_version)


def get_resolved_predictions_all(league: str = None, model_version: int = None) -> list:
    """Unlike get_track_record (capped at `limit`, newest-first, meant for
    the UI feed), this returns every resolved prediction with no cap —
    calibration needs the full history to get stable bucket counts, not
    just the most recent matches. model_version=None returns every version;
    pass a number to keep only rows written by that model generation
    (version 1 also matches rows with a NULL version)."""
    with engine.begin() as conn:
        query = select(predictions).where(predictions.c.resolved == True)  # noqa: E712
        if league:
            query = query.where(predictions.c.league == league)
        query = _filter_model_version(query, model_version)
        rows = conn.execute(query).mappings().all()
    return [dict(r) for r in rows]


def get_calibration_curve(league: str = None, bucket_size: float = 0.1,
                           min_per_bucket: int = 10,
                           model_version: int = CURRENT_MODEL_VERSION) -> dict:
    """
    Checks whether the model's stated confidence can actually be trusted:
    among every past prediction where the model gave its top pick, say,
    70-80% confidence, was it right about 70-80% of the time, or
    systematically over/under-confident? This is standard model
    calibration, done here using your own accumulated track record rather
    than a held-out dataset, since the track record IS the held-out data —
    every row was predicted before the match was played.

    Returns {"buckets": [...], "well_calibrated": bool or None}. A bucket
    with fewer than `min_per_bucket` resolved predictions is dropped — with
    too few matches, "this bucket was 40% accurate" is mostly noise, not a
    real signal about the model.

    This is a DIAGNOSTIC, not a correction: nothing here automatically
    adjusts displayed probabilities. Blending that in uncritically could
    just as easily bake in a fluke from a small early sample as fix a real
    bias. Review the curve yourself once enough data has accumulated (the
    track record tab is the natural place to surface it) before deciding
    whether a correction is warranted.
    """
    # Only the current model generation by default: a curve that mixed in rows
    # from an older, differently-biased model would describe neither model.
    # Pass model_version=None to include every version.
    rows = get_resolved_predictions_all(league, model_version=model_version)
    buckets: Dict[float, Dict[str, int]] = {}
    for r in rows:
        hg, ag = r["actual_home_goals"], r["actual_away_goals"]
        actual = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        predicted, confidence = max(
            [("Home", r["predicted_home_win"]), ("Draw", r["predicted_draw"]),
             ("Away", r["predicted_away_win"])],
            key=lambda x: x[1],
        )
        # A small epsilon before the floor division guards against float
        # imprecision — 0.90 // 0.1 naively evaluates to 8.0 (not 9.0) in
        # IEEE 754 float arithmetic, which would land a 90% confidence in
        # the 80-90% bucket instead of 90-100%.
        bucket_key = min(0.9, ((confidence + 1e-9) // bucket_size) * bucket_size)
        b = buckets.setdefault(bucket_key, {"correct": 0, "total": 0})
        b["total"] += 1
        if predicted == actual:
            b["correct"] += 1

    curve = []
    for bucket_key in sorted(buckets):
        b = buckets[bucket_key]
        if b["total"] < min_per_bucket:
            continue
        curve.append({
            "predicted_confidence_range": f"{bucket_key*100:.0f}-{(bucket_key+bucket_size)*100:.0f}%",
            "actual_accuracy": round(b["correct"] / b["total"], 3),
            "sample_size": b["total"],
        })

    # "Well calibrated" (informally) if every bucket's actual accuracy is
    # within 10 percentage points of its stated confidence range's midpoint.
    well_calibrated = None
    if curve:
        well_calibrated = all(
            abs(c["actual_accuracy"] - (float(c["predicted_confidence_range"].split("-")[0]) / 100 + bucket_size / 2)) <= 0.10
            for c in curve
        )
    return {"buckets": curve, "well_calibrated": well_calibrated,
            "total_resolved_predictions": len(rows)}


def summarize_track_record(rows: list) -> dict:
    if not rows:
        return {"count": 0}
    correct = 0
    brier_sum = 0.0
    staked_profit = 0.0
    bets_placed = 0
    for r in rows:
        hg, ag = r["actual_home_goals"], r["actual_away_goals"]
        actual = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        predicted = max(
            [("Home", r["predicted_home_win"]), ("Draw", r["predicted_draw"]), ("Away", r["predicted_away_win"])],
            key=lambda x: x[1],
        )[0]
        if predicted == actual:
            correct += 1
        outcome_vec = {"Home": (1, 0, 0), "Draw": (0, 1, 0), "Away": (0, 0, 1)}[actual]
        pred_vec = (r["predicted_home_win"], r["predicted_draw"], r["predicted_away_win"])
        brier_sum += sum((p - o) ** 2 for p, o in zip(pred_vec, outcome_vec))
        if r["value_bet_market"]:
            bets_placed += 1
            won = r["value_bet_market"] == actual
            staked_profit += (r["value_bet_odds"] - 1) if won else -1
    return {
        "count": len(rows),
        "accuracy": round(correct / len(rows), 3),
        "avg_brier_score": round(brier_sum / len(rows), 3),  # lower is better, 0 = perfect
        "value_bets_placed": bets_placed,
        "value_bets_profit_units": round(staked_profit, 2),  # assumes 1 unit staked per flagged bet
    }
