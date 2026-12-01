"""Continuous Lichess BOT runner for the existing SFT + MCTS project.

Place at scripts/lichess_bot.py. Requires requests, python-chess, torch and
existing rl.common / search.mcts modules. Python >= 3.10.

    export LICHESS_TOKEN=...       # bot:play scope; never put token in this file
    python scripts/lichess_bot.py --sims 100
    python scripts/lichess_bot.py --time 600 --inc 5 --rating-range 400
    python scripts/lichess_bot.py --challenge SOME_BOT
    python scripts/lichess_bot.py --no-auto-challenge
    python scripts/lichess_bot.py --casual   # casual ONLY, explicitly opt in

Default: rated ONLY (incoming and outgoing), auto-matchmaking, one game, 10+5.
--challenge tries that opponent first, then continues automatic matchmaking.
Run only ONE instance per account. Ctrl-C stops matchmaking and drains games;
a second Ctrl-C forces exit. Keep the host awake and connected.

Search budgeting is estimated, NOT a hard deadline: the existing search API
has no cancellation contract. --initial-seconds-per-sim should be conservative
for your hardware. One simulation is NOT assumed to be raw-policy inference.
Logs contain game results, moves/timing, settings, and rating snapshots. Rating
is specific to Lichess, time-control pool, hardware, and engine configuration.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import chess
import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://lichess.org"
LOG = logging.getLogger("lichess-bot")
TERMINAL = {"aborted", "mate", "resign", "stalemate", "timeout", "draw",
            "outoftime", "cheat", "noStart", "unknownFinish", "variantEnd"}


def perf_key(base, increment):
    seconds = base + 40 * increment
    return ("ultraBullet" if seconds < 30 else "bullet" if seconds < 180 else
            "blitz" if seconds < 480 else "rapid" if seconds < 1500 else "classical")


class RetryLater(RuntimeError):
    pass


class APIClient:
    """Serialize finite requests; streaming connections have independent sessions."""
    def __init__(self, token, stop):
        self.stop = stop
        self.headers = {"Authorization": f"Bearer {token}",
                        "User-Agent": "SFT-MCTS-LichessBot/2.0"}
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.lock = threading.Lock()
        self.cooldown_until = 0.0

    def check(self, response):
        if response.status_code == 429:
            try:
                wait = max(60, float(response.headers.get("Retry-After", 60)))
            except ValueError:
                wait = 60
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + wait)
            raise RetryLater(f"HTTP 429; API cooldown {wait:.0f}s")
        response.raise_for_status()

    def request(self, method, path, **kwargs):
        # POST requests are deliberately not automatically retried: their outcome
        # can be uncertain after a network timeout. Reconcile server state first.
        with self.lock:
            if time.monotonic() < self.cooldown_until:
                raise RetryLater("API cooldown active")
            with self.session.request(method, API + path, timeout=(5, 15), **kwargs) as r:
                self.check(r)
                return r.json() if r.content else {}

    def online(self):
        with self.lock:
            if time.monotonic() < self.cooldown_until:
                raise RetryLater("API cooldown active")
            with self.session.get(API + "/api/bot/online", params={"nb": 512},
                                  timeout=(5, 20)) as r:
                self.check(r)
                return [json.loads(line) for line in r.text.splitlines() if line.strip()]

    def stream(self, path):
        if time.monotonic() < self.cooldown_until:
            raise RetryLater("API cooldown active")
        with requests.Session() as session:
            session.headers.update(self.headers)
            with session.get(API + path, stream=True, timeout=(10, 45)) as r:
                self.check(r)
                for line in r.iter_lines(chunk_size=1):
                    if self.stop.is_set():
                        return
                    if line:
                        yield json.loads(line)


class LichessBot:
    def __init__(self, token, engine, args):
        self.a, self.engine = args, engine
        self.stop = threading.Event()
        self.draining = False
        self.api = APIClient(token, self.stop)
        self.events = queue.Queue()
        # Only the supervisor mutates these structures (no check/add races).
        self.active = {}           # game ID -> worker thread
        self.pending = {}          # challenge ID -> expiration/grace deadline
        self.closed = set()
        self.cooldowns = {}
        self.engine_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.seconds_per_sim = args.initial_seconds_per_sim
        self.next_match = 0.0
        self.next_sync = 0.0
        self.next_rating = 0.0
        self.uncertain_until = 0.0
        self.first_opponent = args.challenge
        account = self.api.request("GET", "/api/account")
        if account.get("title") != "BOT":
            raise ValueError("Account is not a BOT; use --upgrade only if intended.")
        self.me = account["id"].lower()
        self.perf = perf_key(args.time, args.inc)
        self.rating = 1500
        self.a.log.parent.mkdir(parents=True, exist_ok=True)
        self.record("startup", user=self.me, config={k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()})
        LOG.info("Logged in as %s; %s only; %s %s+%s; auto=%s", self.me,
                 "casual" if args.casual else "rated", self.perf,
                 args.time / 60, args.inc, args.auto_challenge)

    def record(self, event, **fields):
        with self.log_lock:
            with self.a.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": time.time(), "event": event, **fields}) + "\n")

    def capacity(self):
        return len(set(self.active) | set(self.pending)) < self.a.max_games

    def eligible(self, ch):
        tc = ch.get("timeControl", {})
        base = tc.get("limit")
        inc = tc.get("increment", 0)
        return (ch.get("variant", {}).get("key") == "standard"
                and tc.get("type") == "clock" and isinstance(base, (int, float))
                and self.a.min_base <= base <= self.a.max_base
                and bool(ch.get("rated")) == (not self.a.casual)
                and (self.a.accept_any_speed or perf_key(base, inc) == self.perf))

    def handle_challenge(self, ch):
        cid = ch["id"]
        if ch.get("challenger", {}).get("id", "").lower() == self.me:
            return   # outgoing challenge notifications are not incoming requests
        if cid in self.pending or cid in self.active:
            return
        ok = (not self.draining and time.monotonic() >= self.uncertain_until
              and self.eligible(ch) and self.capacity())
        if not ok:
            self.api.request("POST", f"/api/challenge/{cid}/decline", data={"reason": "generic"})
            LOG.info("Declined %s: filter/capacity", cid)
            return
        self.pending[cid] = time.monotonic() + 120
        try:
            self.api.request("POST", f"/api/challenge/{cid}/accept")
            LOG.info("Accepted %s from %s", cid, ch["challenger"].get("name"))
        except Exception:
            # Keep the reservation: the server may have accepted before timeout.
            self.next_sync = 0
            raise

    def start_game(self, gid):
        self.pending.pop(gid, None)
        if gid in self.active or gid in self.closed:
            return
        worker = threading.Thread(target=self.play_game, args=(gid,), daemon=True,
                                  name=f"game-{gid}")
        self.active[gid] = worker
        worker.start()

    def reconcile(self):
        # Successful server reconciliation is required before releasing expired
        # reservations or resuming matchmaking after an uncertain POST.
        games = self.api.request("GET", "/api/account/playing").get("nowPlaying", [])
        for game in games:
            self.start_game(game["gameId"])
        now = time.monotonic()
        self.pending = {cid: expiry for cid, expiry in self.pending.items() if expiry > now}
        if now >= self.uncertain_until:
            self.uncertain_until = 0
        self.next_sync = now + 30

    def refresh_rating(self):
        user = self.api.request("GET", f"/api/user/{self.me}")
        perfs = user.get("perfs", {})
        p = perfs.get(self.perf, {})
        self.rating = p.get("rating", self.rating)
        self.record("rating", perf=self.perf, perfs=perfs)
        LOG.info("%s rating=%s%s RD=%s games=%s", self.perf, self.rating,
                 "?" if p.get("prov") else "", p.get("rd", "?"), p.get("games", 0))
        self.next_rating = time.monotonic() + 300

    def matchmaking(self):
        now = time.monotonic()
        if (self.draining or not self.a.auto_challenge and not self.first_opponent
                or not self.capacity() or self.pending or self.uncertain_until
                or now < self.next_match):
            return
        self.next_match = now + self.a.challenge_interval
        # Reconcile immediately before creating a new challenge, also on startup.
        self.reconcile()
        if not self.capacity() or self.pending:
            return
        if self.first_opponent:
            opponent, self.first_opponent = self.first_opponent, None
        else:
            bots = self.api.online()
            candidates = []
            for bot in bots:
                uid = bot.get("id", bot.get("username", "")).lower()
                if not uid or uid == self.me or self.cooldowns.get(uid, 0) > now:
                    continue
                p = bot.get("perfs", {}).get(self.perf, {})
                rating = p.get("rating", 1500)
                if abs(rating - self.rating) <= self.a.rating_range:
                    candidates.append(uid)
            if not candidates:
                LOG.info("No eligible online bots; will retry later")
                return
            opponent = random.choice(candidates)
        self.cooldowns[opponent.lower()] = now + self.a.opponent_cooldown
        # Serial supervisor prevents incoming accepts while this POST is in flight.
        try:
            result = self.api.request("POST", f"/api/challenge/{opponent}", data={
                "rated": str(not self.a.casual).lower(), "clock.limit": self.a.time,
                "clock.increment": self.a.inc, "variant": "standard", "color": "random"})
            challenge = result.get("challenge", result)
            cid = challenge["id"]
            self.pending[cid] = time.monotonic() + self.a.challenge_timeout
            LOG.info("Challenged %s (%s)", opponent, cid)
            self.record("challenge", opponent=opponent, challenge_id=cid)
        except Exception:
            # Realtime challenges expire server-side after 20s. Leave a larger
            # uncertainty window and reconcile ongoing games before sending more.
            self.uncertain_until = time.monotonic() + 90
            self.next_sync = 0
            raise

    def expire_challenges(self):
        now = time.monotonic()
        expired = [cid for cid, expiry in self.pending.items() if expiry <= now]
        if not expired:
            return
        for cid in expired:
            try:
                self.api.request("POST", f"/api/challenge/{cid}/cancel")
            except requests.HTTPError as e:
                if e.response.status_code not in (400, 404, 410):
                    raise
        self.reconcile()

    def choose(self, board, state, color, received_at):
        # Include waiting for the shared engine in elapsed clock time.
        with self.engine_lock:
            left = state["wtime" if color else "btime"] / 1000
            inc = state.get("winc" if color else "binc", 0) / 1000
            left = max(0, left - (time.monotonic() - received_at))
            usable = max(0, left - self.a.move_overhead)
            budget = min(self.a.max_move_seconds, usable,
                         max(0, usable / 30 + 0.8 * inc))
            sims = max(1, min(self.a.sims, int(budget / max(self.seconds_per_sim * 1.5, 0.001))))
            start = time.monotonic()
            result = self.engine.search(board, num_sims=sims, temperature=0.0)
            elapsed = time.monotonic() - start
            # Rise quickly after slow searches; decay slowly after faster ones.
            observed = elapsed / sims
            self.seconds_per_sim = max(observed, 0.9 * self.seconds_per_sim + 0.1 * observed)
            move = result["move"]
            if isinstance(move, str):
                move = chess.Move.from_uci(move)
            if move not in board.legal_moves:
                raise ValueError(f"Engine returned illegal move {move}")
            return move, sims, elapsed, budget

    def play_game(self, gid):
        color = None
        initial_fen = None
        metadata = {}
        submitted = None
        backoff = 1
        while not self.stop.is_set():
            try:
                for event in self.api.stream(f"/api/bot/game/stream/{gid}"):
                    received = time.monotonic()
                    if event["type"] == "gameFull":
                        color = event["white"].get("id", "").lower() == self.me
                        initial_fen = event.get("initialFen", "startpos")
                        state = event["state"]
                        metadata = {k: event.get(k) for k in
                                    ("white", "black", "rated", "speed", "clock", "variant")}
                        # This authoritative snapshot resolves ambiguous submissions.
                        submitted = None
                    elif event["type"] == "gameState" and color is not None:
                        state = event
                    else:
                        continue
                    backoff = 1
                    status = state["status"]
                    if status in TERMINAL:
                        self.record("game_end", game_id=gid, status=status,
                                    winner=state.get("winner"), moves=state.get("moves", ""),
                                    metadata=metadata, color="white" if color else "black")
                        LOG.info("Game %s ended: %s winner=%s", gid, status, state.get("winner"))
                        self.events.put({"type": "workerFinished", "gid": gid})
                        return
                    if status != "started":
                        continue
                    moves = state.get("moves", "")
                    board = chess.Board(
                        chess.STARTING_FEN if initial_fen in (None, "startpos") else initial_fen)
                    for uci in moves.split():
                        board.push_uci(uci)
                    if board.turn != color or moves == submitted or board.is_game_over():
                        continue
                    move, sims, elapsed, budget = self.choose(board, state, color, received)
                    self.api.request("POST", f"/api/bot/game/{gid}/move/{move.uci()}")
                    submitted = moves
                    self.record("move", game_id=gid, ply=board.ply() + 1, move=move.uci(),
                                sims=sims, seconds=elapsed, budget=budget,
                                wtime=state.get("wtime"), btime=state.get("btime"))
                    LOG.info("%s ply=%s %s sims=%s %.2fs", gid, board.ply() + 1,
                             move.uci(), sims, elapsed)
                raise ConnectionError("Game stream closed")
            except Exception as e:
                LOG.warning("Game %s interrupted (%s); reconnecting", gid, type(e).__name__)
                self.record("game_error", game_id=gid, error=type(e).__name__)
                # Persistent engine/HTTP errors remain visible and do not release
                # a live slot. Always reconnect for authoritative server state.
                delay = max(backoff, self.api.cooldown_until - time.monotonic())
                if self.stop.wait(max(0, delay)):
                    return
                backoff = min(30, backoff * 2)

    def listen(self):
        backoff = 1
        while not self.stop.is_set():
            try:
                for event in self.api.stream("/api/stream/event"):
                    backoff = 1
                    self.events.put(event)
                raise ConnectionError("Event stream closed")
            except Exception as e:
                LOG.warning("Event stream interrupted (%s); reconnecting", type(e).__name__)
                self.events.put({"type": "resync"})
                delay = max(backoff, self.api.cooldown_until - time.monotonic())
                if self.stop.wait(max(0, delay)):
                    return
                backoff = min(30, backoff * 2)

    def handle_event(self, ev):
        kind = ev.get("type")
        if kind == "challenge":
            self.handle_challenge(ev["challenge"])
        elif kind == "gameStart":
            game = ev["game"]
            self.start_game(game.get("gameId", game.get("id")))
        elif kind in ("challengeDeclined", "challengeCanceled"):
            self.pending.pop(ev["challenge"]["id"], None)
        elif kind == "workerFinished":
            gid = ev["gid"]
            self.active.pop(gid, None)
            self.closed.add(gid)
            self.next_rating = 0
        elif kind in ("resync", "gameFinish"):
            self.next_sync = 0

    def run(self):
        threading.Thread(target=self.listen, daemon=True, name="events").start()
        try:
            while not self.stop.is_set():
                try:
                    try:
                        event = self.events.get(timeout=1)
                    except queue.Empty:
                        event = None
                    if event:
                        self.handle_event(event)
                    now = time.monotonic()
                    if now < self.api.cooldown_until:
                        continue
                    self.expire_challenges()
                    if now >= self.next_sync:
                        self.next_sync = now + 10   # bounded retry frequency on failure
                        self.reconcile()
                    if now >= self.next_rating:
                        self.next_rating = now + 60
                        self.refresh_rating()
                    self.matchmaking()
                    if self.draining and not self.active and not self.pending and not self.uncertain_until:
                        break
                except KeyboardInterrupt:
                    if self.draining:
                        raise
                    self.draining = True
                    # A signal may interrupt a challenge POST after server acceptance.
                    self.uncertain_until = max(self.uncertain_until, time.monotonic() + 90)
                    self.next_sync = 0
                    LOG.info("Stopping matchmaking; finishing active games. Ctrl-C again forces exit.")
                except Exception as e:
                    LOG.warning("Supervisor: %s", type(e).__name__)
                    self.record("supervisor_error", error=type(e).__name__)
                    self.stop.wait(2)
        finally:
            self.stop.set()
            LOG.info("Runner stopped")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/rl_ppo_v4_tactical/ppo_best.pt"))
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--upgrade", action="store_true")
    ap.add_argument("--challenge", help="Try this username first, then use auto matchmaking")
    ap.add_argument("--time", type=int, default=600, help="Outgoing base seconds (default: 600)")
    ap.add_argument("--inc", type=int, default=5)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--casual", action="store_true", help="Casual ONLY instead of rated ONLY")
    mode.add_argument("--rated", action="store_true", help="Rated ONLY (already the default)")
    ap.add_argument("--auto-challenge", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-games", type=int, default=1)
    ap.add_argument("--min-base", type=int, default=180)
    ap.add_argument("--max-base", type=int, default=900)
    ap.add_argument("--accept-any-speed", action="store_true", help="Allow incoming games in other rating pools")
    ap.add_argument("--rating-range", type=int, default=500, help="Opponent rating distance in the selected pool")
    ap.add_argument("--challenge-interval", type=float, default=60)
    ap.add_argument("--challenge-timeout", type=float, default=30, help="Seconds before cancel/reconciliation; server normally expires challenges after 20s")
    ap.add_argument("--opponent-cooldown", type=float, default=1800)
    ap.add_argument("--move-overhead", type=float, default=1.5)
    ap.add_argument("--max-move-seconds", type=float, default=15)
    ap.add_argument("--initial-seconds-per-sim", type=float, default=0.25)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--log", type=Path, default=ROOT / "logs/lichess_bot.jsonl")
    a = ap.parse_args(argv)
    if a.sims < 1 or a.max_games < 1 or a.rating_range < 0:
        ap.error("sims/max-games must be positive; rating-range must be nonnegative")
    if a.time not in (0, 15, 30, 45, 60, 90) and not (0 < a.time <= 10800 and a.time % 60 == 0):
        ap.error("Invalid Lichess clock limit")
    if not 0 <= a.inc <= 60 or perf_key(a.time, a.inc) == "ultraBullet":
        ap.error("Invalid increment or unsupported UltraBullet time control")
    if not 0 <= a.min_base <= a.max_base:
        ap.error("Expected 0 <= min-base <= max-base")
    if (a.challenge_interval < 30 or a.challenge_timeout < 20 or a.opponent_cooldown < 60
            or a.move_overhead < 0 or a.max_move_seconds <= 0 or a.initial_seconds_per_sim <= 0):
        ap.error("Use interval >=30s, timeout >=20s, cooldown >=60s and positive search budgets")
    return a


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = parse_args()
    token = os.environ.get("LICHESS_TOKEN")
    if not token:
        sys.exit("Set LICHESS_TOKEN first (bot:play scope).")
    if a.upgrade:
        result = APIClient(token, threading.Event()).request("POST", "/api/bot/account/upgrade")
        print(result)
        return
    # Lazy imports allow --help and transport tests without project/model dependencies.
    import torch
    sys.path.insert(0, str(ROOT))
    from rl.common import load_model_from_checkpoint
    from search.mcts import MCTSEngine
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dev = torch.device(device)
    model = load_model_from_checkpoint(a.ckpt, device=dev, use_value_head=None)
    model.eval()
    engine = MCTSEngine(model, device=dev)
    bot = LichessBot(token, engine, a)
    try:
        bot.run()
    except KeyboardInterrupt:
        LOG.info("Forced shutdown")


if __name__ == "__main__":
    main()
