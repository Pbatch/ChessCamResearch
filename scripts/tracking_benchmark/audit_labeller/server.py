"""Local HTML tool for auditing and relabelling suspicious benchmark moves/timestamps.

Serves the seekable game videos alongside their overlay_moves.json move lists,
validates move edits with python-chess, saves changes atomically (creating a
one-time overlay_moves.json.bak backup), and lets you toggle game exclusions in
scripts/tracking_benchmark/config.json.

Usage:
    uv run python -m scripts.tracking_benchmark.audit_labeller.server
    uv run python -m scripts.tracking_benchmark.audit_labeller.server --port 8080
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import chess
from loguru import logger

from camera_chess.config import REPO_ROOT, get_config
from camera_chess.local_server import LocalHandler, save_json, serve
from scripts.tracking_benchmark.run import discover_games, load_config

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page.html"
BENCH_CFG_PATH = REPO_ROOT / "scripts" / "tracking_benchmark" / "config.json"
DEFAULT_STATUS_PATH = REPO_ROOT / "outputs" / "temporal_scorer" / "audit_status.json"

# Curated audit queue from the validation benchmark audit (tau=0.90, hold=2 + global timing scan).
AUDIT_QUEUE: list[dict[str, Any]] = [
    # 1. Confirmed wrong move in overlay
    {
        "id": "yunker/6h7ND0jok5I#56",
        "key": "yunker/6h7ND0jok5I",
        "ply": 56,
        "category": "wrong_move",
        "sent": "Rb1",
        "send_t": 386.75,
        "note": "Overlay says Ra1@368.0s; physical board shows Rb1@~385s (all 3 trackers sent Rb1).",
    },
    {
        "id": "yunker/ODV_Gg5Ai3A#58",
        "key": "yunker/ODV_Gg5Ai3A",
        "ply": 58,
        "category": "wrong_move",
        "sent": "Bh6",
        "send_t": 676.75,
        "note": "Overlay says Bh4@675.6s; physical board shows Bh6 before handshake (all 3 trackers sent Bh6).",
    },
    # 2. Confirmed physical-board takebacks
    {
        "id": "anna_cramling/nZZ5_4acw2Q#48",
        "key": "anna_cramling/nZZ5_4acw2Q",
        "ply": 48,
        "category": "takeback",
        "sent": "Qf2",
        "send_t": 533.75,
        "note": "Physical takeback: Anna played Qf2@~533s, took it back, then played e5@539.8s (all 3 trackers sent Qf2).",
    },
    {
        "id": "anna_cramling/ubmcXisQ7d0#8",
        "key": "anna_cramling/ubmcXisQ7d0",
        "ply": 8,
        "category": "takeback",
        "sent": "Nf3",
        "send_t": 42.75,
        "note": "Physical takeback: White played Nf3@~42.5s, picked it back up, played d3@47.2s (all 3 trackers sent Nf3).",
    },
    {
        "id": "yunker/UTRCkV0zOJ4#8",
        "key": "yunker/UTRCkV0zOJ4",
        "ply": 8,
        "category": "takeback",
        "sent": "cxb5",
        "send_t": 31.50,
        "note": "Physical takeback: White played cxb5@~31s, Black stopped him, reset pawns, played Nf3@36.6s.",
    },
    # 3. Post-resignation / occluded end-of-game
    {
        "id": "chessflow/Q2l-Oh2L0Rk#94",
        "key": "chessflow/Q2l-Oh2L0Rk",
        "ply": 94,
        "category": "post_game",
        "sent": "Rf4",
        "send_t": 651.50,
        "note": "Board occluded by 1-0 accuracy banner & scoresheet signing by 647s; 93:Kg5 & 94:Rf5# both at 648.6s.",
    },
    # 4. Timestamp / sync issues
    {
        "id": "yunker/49M5y31RQKs#99",
        "key": "yunker/49M5y31RQKs",
        "ply": 99,
        "category": "timestamp",
        "sent": "Kd6",
        "send_t": 655.00,
        "note": "Touch-move dispute: Black holds king on d6 from 654s past 670s while overlay jumped to Kd5@653.6s.",
    },
    {
        "id": "yunker/XS2swc0PJf8#79",
        "key": "yunker/XS2swc0PJf8",
        "ply": 79,
        "category": "timestamp",
        "sent": "Kf7",
        "send_t": 634.00,
        "note": "Black king moves at 632s and stays put while overlay shifts Kg6@630.6 -> Kf6@635.6.",
    },
    {
        "id": "yunker/PkZuWg9hlFQ_game_1#33",
        "key": "yunker/PkZuWg9hlFQ_game_1",
        "ply": 33,
        "category": "timestamp",
        "sent": "Rac8",
        "send_t": 251.00,
        "note": "Overlay lags ~2s behind fast exchange: Rac8 (ply 35) already on board at 250s.",
    },
    {
        "id": "chessflow/HPF_nmJH7oY#53",
        "key": "chessflow/HPF_nmJH7oY",
        "ply": 53,
        "category": "timestamp",
        "sent": "Re7",
        "send_t": 284.00,
        "note": "Overlay lags ~2s behind fast exchange: Re7 (ply 55) already on board at 284s.",
    },
    {
        "id": "chessflow/_xyQCyRJlGk#59",
        "key": "chessflow/_xyQCyRJlGk",
        "ply": 59,
        "category": "timestamp",
        "sent": None,
        "send_t": 465.75,
        "note": "Large timestamp offset: p28 (+13s), p39 (+20s), p59 (+29s), p60 (+27s) early in overlay.",
    },
    {
        "id": "chessflow/u192hI5sQ3w#47",
        "key": "chessflow/u192hI5sQ3w",
        "ply": 47,
        "category": "timestamp",
        "sent": None,
        "send_t": 425.75,
        "note": "Large timestamp offset: a5 labeled at 389.4s but appears on board around 425.8s (+36s).",
    },
    {
        "id": "yunker/vATMgKSjy3c#95",
        "key": "yunker/vATMgKSjy3c",
        "ply": 95,
        "category": "timestamp",
        "sent": None,
        "send_t": 775.25,
        "note": "Large timestamp offset: Nc8 labeled at 748.0s but appears on board around 775.3s (+27s).",
    },
    {
        "id": "yunker/lqPWbHwlYuA#20",
        "key": "yunker/lqPWbHwlYuA",
        "ply": 20,
        "category": "timestamp",
        "sent": None,
        "send_t": 201.75,
        "note": "Large timestamp offset: fxg3 labeled at 187.2s but appears on board around 201.8s (+15s).",
    },
    {
        "id": "chessflow/_ocDTo-HD3c#56",
        "key": "chessflow/_ocDTo-HD3c",
        "ply": 56,
        "category": "timestamp",
        "sent": None,
        "send_t": 356.25,
        "note": "Large timestamp offset: Qf1 labeled at 345.6s but appears on board around 356.3s (+11s).",
    },
]


def resolve_game_dir(key: str) -> Path | None:
    root = get_config().DATA_ROOT
    d = root / key
    return d if (d / "overlay_moves.json").is_file() else None


def load_overlay(game_dir: Path) -> list[dict[str, Any]]:
    return json.loads((game_dir / "overlay_moves.json").read_text())


def parse_move_list(ucis: list[str], times: list[float]) -> tuple[list[dict[str, Any]], str | None]:
    board = chess.Board()
    rows = []
    err = None
    for idx, uci in enumerate(ucis):
        t = float(times[idx]) if idx < len(times) else 0.0
        move_num = idx // 2 + 1
        color = "white" if idx % 2 == 0 else "black"
        try:
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                raise ValueError(f"Illegal move {uci} at ply {idx}")
            san = board.san(mv)
            board.push(mv)
            rows.append(
                {
                    "ply": idx,
                    "moveNum": move_num,
                    "color": color,
                    "uci": uci,
                    "san": san,
                    "time": round(t, 2),
                    "legal": True,
                }
            )
        except ValueError as e:
            if err is None:
                err = f"ply {idx} ({uci}): {e}"
            rows.append(
                {
                    "ply": idx,
                    "moveNum": move_num,
                    "color": color,
                    "uci": uci,
                    "san": uci,
                    "time": round(t, 2),
                    "legal": False,
                }
            )
    return rows, err


def parse_user_move(board: chess.Board, text: str) -> tuple[chess.Move | None, str | None]:
    s = text.strip()
    if not s:
        return None, "Empty move"
    # Try SAN first, then UCI
    try:
        mv = board.parse_san(s)
        return mv, None
    except ValueError:
        mv = None
    try:
        mv = chess.Move.from_uci(s.lower())
        if mv in board.legal_moves:
            return mv, None
        return None, f"Move '{s}' is not legal in this position"
    except ValueError:
        return None, f"Could not parse '{s}' as SAN or UCI in this position"


def validate_replacement(ucis: list[str], ply: int, new_text: str) -> dict[str, Any]:
    if ply < 0 or ply >= len(ucis):
        return {"ok": False, "error": f"Ply {ply} out of range (0..{len(ucis) - 1})"}
    board = chess.Board()
    for i in range(ply):
        mv = chess.Move.from_uci(ucis[i])
        if mv not in board.legal_moves:
            return {"ok": False, "error": f"Earlier ply {i} ({ucis[i]}) is already illegal"}
        board.push(mv)
    mv, err = parse_user_move(board, new_text)
    if mv is None:
        legal_sample = [board.san(m) for m in list(board.legal_moves)[:25]]
        return {"ok": False, "error": err, "legalMoves": legal_sample}
    new_san = board.san(mv)
    new_uci = mv.uci()
    board.push(mv)
    broken = []
    for i in range(ply + 1, len(ucis)):
        try:
            nxt = chess.Move.from_uci(ucis[i])
            if nxt not in board.legal_moves:
                broken.append({"ply": i, "uci": ucis[i]})
                break
            board.push(nxt)
        except ValueError:
            broken.append({"ply": i, "uci": ucis[i]})
            break
    return {
        "ok": True,
        "uci": new_uci,
        "san": new_san,
        "downstreamLegal": len(broken) == 0,
        "firstBroken": broken[0] if broken else None,
    }


def main():
    p = argparse.ArgumentParser(description="HTML audit & relabelling tool for tracking benchmark mistakes")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = p.parse_args()

    status_path: Path = args.status_file
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_map: dict[str, str] = json.loads(status_path.read_text()) if status_path.is_file() else {}

    cfg = load_config()
    val_games = discover_games(cfg, "validation")
    all_keys = sorted({g.dataset_key for g in val_games} | {item["key"] for item in AUDIT_QUEUE})

    def get_excluded() -> set[str]:
        return set(json.loads(BENCH_CFG_PATH.read_text()).get("exclude", []))

    def get_takebacks() -> dict[str, list[int]]:
        raw = json.loads(BENCH_CFG_PATH.read_text()).get("takeback_plies", {})
        return {k: sorted({int(p) for p in v}) for k, v in raw.items() if v}

    def set_takeback(key: str, ply: int, is_takeback: bool) -> list[int]:
        data = json.loads(BENCH_CFG_PATH.read_text())
        tb: dict[str, list[int]] = dict(data.get("takeback_plies", {}))
        plies = {int(p) for p in tb.get(key, [])}
        if is_takeback:
            plies.add(ply)
        else:
            plies.discard(ply)
        if plies:
            tb[key] = sorted(plies)
        else:
            tb.pop(key, None)
        data["takeback_plies"] = dict(sorted(tb.items()))
        tmp = BENCH_CFG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(BENCH_CFG_PATH)
        return sorted(plies)

    def set_excluded(key: str, exclude: bool) -> list[str]:
        data = json.loads(BENCH_CFG_PATH.read_text())
        ex = list(data.get("exclude", []))
        if exclude and key not in ex:
            ex.append(key)
        elif not exclude and key in ex:
            ex.remove(key)
        data["exclude"] = ex
        tmp = BENCH_CFG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(BENCH_CFG_PATH)
        return ex

    def write_overlay(game_dir: Path, payload: list[dict[str, Any]]) -> None:
        target = game_dir / "overlay_moves.json"
        bak = game_dir / "overlay_moves.json.bak"
        if not bak.exists():
            shutil.copy2(target, bak)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1) + "\n")
        tmp.replace(target)

    class Handler(LocalHandler):
        def do_GET(self):
            r = self.route
            if r == "/":
                self.send_page(PAGE)
                return

            if r == "/api/queue":
                excluded = get_excluded()
                takebacks = get_takebacks()
                items = []
                for item in AUDIT_QUEUE:
                    gdir = resolve_game_dir(item["key"])
                    if gdir is None:
                        continue
                    game = load_overlay(gdir)[0]
                    rows, _ = parse_move_list(game["moves"], game["times"])
                    ply = min(item["ply"], len(rows) - 1) if rows else 0
                    row = rows[ply] if rows else None
                    items.append(
                        {
                            **item,
                            "truthSan": row["san"] if row else None,
                            "truthUci": row["uci"] if row else None,
                            "truthTime": row["time"] if row else None,
                            "totalPlies": len(rows),
                            "excluded": item["key"] in excluded,
                            "isTakeback": item["ply"] in takebacks.get(item["key"], []),
                            "status": status_map.get(item["id"], "pending"),
                        }
                    )
                self.send_json({"queue": items, "allGames": all_keys, "excluded": sorted(excluded)})
                return

            if r.startswith("/api/game/"):
                key = r[len("/api/game/") :]
                gdir = resolve_game_dir(key)
                if gdir is None:
                    self.send_error(404)
                    return
                game = load_overlay(gdir)[0]
                rows, err = parse_move_list(game["moves"], game["times"])
                self.send_json(
                    {
                        "key": key,
                        "moves": rows,
                        "error": err,
                        "hasBackup": (gdir / "overlay_moves.json.bak").is_file(),
                        "excluded": key in get_excluded(),
                        "takebackPlies": get_takebacks().get(key, []),
                        "hasVideo": (gdir / "video.mp4").is_file(),
                    }
                )
                return

            if r.startswith("/video/"):
                key = r[len("/video/") :]
                gdir = resolve_game_dir(key)
                if gdir is None or not (gdir / "video.mp4").is_file():
                    self.send_error(404)
                    return
                self.send_video(gdir / "video.mp4")
                return

            self.send_error(404)

        def do_POST(self):
            r = self.route
            body = self.read_json()

            if r == "/api/validate_move":
                key = body.get("key", "")
                gdir = resolve_game_dir(key)
                if gdir is None:
                    self.send_error(404)
                    return
                game = load_overlay(gdir)[0]
                res = validate_replacement(game["moves"], int(body["ply"]), str(body.get("move", "")))
                self.send_json(res)
                return

            if r == "/api/edit_ply":
                key = body.get("key", "")
                gdir = resolve_game_dir(key)
                if gdir is None:
                    self.send_error(404)
                    return
                ply = int(body["ply"])
                payload = load_overlay(gdir)
                game = payload[0]
                if ply < 0 or ply >= len(game["moves"]):
                    self.send_json({"ok": False, "error": "Ply out of range"}, status=400)
                    return

                if "move" in body and body["move"] is not None and str(body["move"]).strip() != "":
                    val = validate_replacement(game["moves"], ply, str(body["move"]))
                    if not val["ok"]:
                        self.send_json(val, status=400)
                        return
                    if not val["downstreamLegal"] and not body.get("allowBrokenDownstream"):
                        self.send_json(
                            {
                                "ok": False,
                                "error": f"Changing ply {ply} to {val['san']} makes ply {val['firstBroken']['ply']} ({val['firstBroken']['uci']}) illegal.",
                                "firstBroken": val["firstBroken"],
                            },
                            status=400,
                        )
                        return
                    game["moves"][ply] = val["uci"]

                if "time" in body and body["time"] is not None:
                    game["times"][ply] = round(float(body["time"]), 2)

                write_overlay(gdir, payload)
                rows, err = parse_move_list(game["moves"], game["times"])
                logger.info(f"Updated {key} ply {ply}: move={game['moves'][ply]} time={game['times'][ply]}")
                self.send_json({"ok": True, "moves": rows, "error": err, "hasBackup": True})
                return

            if r == "/api/truncate":
                key = body.get("key", "")
                gdir = resolve_game_dir(key)
                if gdir is None:
                    self.send_error(404)
                    return
                keep_plies = int(body["keepPlies"])
                payload = load_overlay(gdir)
                game = payload[0]
                if keep_plies < 1 or keep_plies > len(game["moves"]):
                    self.send_json({"ok": False, "error": "Invalid keepPlies"}, status=400)
                    return
                game["moves"] = game["moves"][:keep_plies]
                game["times"] = game["times"][:keep_plies]
                write_overlay(gdir, payload)
                rows, err = parse_move_list(game["moves"], game["times"])
                logger.info(f"Truncated {key} to {keep_plies} plies")
                self.send_json({"ok": True, "moves": rows, "error": err, "hasBackup": True})
                return

            if r == "/api/restore_backup":
                key = body.get("key", "")
                gdir = resolve_game_dir(key)
                if gdir is None:
                    self.send_error(404)
                    return
                bak = gdir / "overlay_moves.json.bak"
                if not bak.is_file():
                    self.send_json({"ok": False, "error": "No backup exists"}, status=404)
                    return
                shutil.copy2(bak, gdir / "overlay_moves.json")
                game = load_overlay(gdir)[0]
                rows, err = parse_move_list(game["moves"], game["times"])
                logger.info(f"Restored backup for {key}")
                self.send_json({"ok": True, "moves": rows, "error": err, "hasBackup": True})
                return

            if r == "/api/exclude":
                key = str(body.get("key", ""))
                exclude = bool(body.get("exclude", False))
                ex = set_excluded(key, exclude)
                logger.info(f"{'Excluded' if exclude else 'Un-excluded'} {key} in config.json")
                self.send_json({"ok": True, "excluded": key in ex, "allExcluded": ex})
                return

            if r == "/api/takeback":
                key = str(body.get("key", ""))
                ply = int(body["ply"])
                is_tb = bool(body.get("takeback", False))
                plies = set_takeback(key, ply, is_tb)
                logger.info(f"{'Marked' if is_tb else 'Unmarked'} {key} ply {ply} as takeback in config.json")
                self.send_json({"ok": True, "takebackPlies": plies})
                return

            if r == "/api/status":
                item_id = str(body.get("id", ""))
                st = str(body.get("status", "pending"))
                status_map[item_id] = st
                save_json(status_path, status_map)
                self.send_json({"ok": True})
                return

            self.send_error(404)

    serve(Handler, args.port, f"Tracking benchmark audit labeller ({len(AUDIT_QUEUE)} queued items)", host=args.host)


if __name__ == "__main__":
    main()
