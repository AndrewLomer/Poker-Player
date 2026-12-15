import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from test_predict import have_models

pytestmark = pytest.mark.skipif(not have_models, reason="trained models not present")


def test_browser_view_over_http(tmp_path):
    """The page loads; /state shows your cards but never opponents' during a hand; clicks reach the engine; bad
    amounts come back as log lines; quit ends the session (later posts are refused); hands are saved as usual."""
    from poker_player.practice import Practice
    from poker_player.predict import Predictor
    from poker_player.web import Bridge, make_server, start_engine

    bridge = Bridge(delay=0.0)
    pr = Practice(Predictor(), 6, 4, seed=7, inp=bridge.inp, out=bridge.out, save=tmp_path / "w.phhs")
    srv = make_server(pr, bridge, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    start_engine(pr, bridge)

    def state():
        return json.loads(urllib.request.urlopen(url + "/state").read())

    def post(cmd):
        req = urllib.request.Request(url + "/action", data=json.dumps({"cmd": cmd}).encode())
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code

    def wait(*phases):
        for _ in range(600):
            s = state()
            if s["phase"] in phases:
                return s
            time.sleep(0.05)
        raise AssertionError(f"never reached {phases}")

    try:
        assert b"<title>Poker Player" in urllib.request.urlopen(url + "/").read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/nope")
        s = wait("action")
        t = s["table"]
        me = [x for x in t["seats"] if x["you"]]
        assert len(t["seats"]) == 6 and len(me) == 1 and me[0]["seat"] == 4 and len(me[0]["cards"]) == 4
        assert not any(x["cards"] for x in t["seats"] if not x["you"])
        p = t["pending"]
        assert p["street"] == "preflop" and p["to_call"] > 0 and p["min"] <= p["max"] and set(p["hint"]["probs"])
        assert post(f"b {p['max'] + 50}") == 200                     # illegal: the engine answers in the log
        s = wait("action")
        assert any("legal:" in line for line in s["log"]) or any("legal:" in line for line in bridge.lines)
        decisions, betweens = 0, 0
        while betweens < 2 and decisions < 60:
            s = wait("action", "between")
            if s["phase"] == "action":
                assert not any(x["cards"] for x in s["table"]["seats"] if not x["you"] and s["table"]["in_hand"])
                assert post("c") == 200
                decisions += 1
            else:
                betweens += 1
                assert post("" if betweens < 2 else "quit") == 200
        s = wait("over")
        assert "Session over:" in bridge.lines and post("c") == 409
        assert (tmp_path / "w.phhs").exists() and pr.hands == 2
        assert len(json.loads(urllib.request.urlopen(url + "/api/hands").read())) == 2    # the review link
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_pages_and_replays(tmp_path):
    """Saved hands come back as a hand list, long-run stats and step-by-step replays whose last step matches the
    file's finishing stacks; your decisions carry the review; only saved .phhs names can be opened."""
    from poker_player.practice import Practice
    from poker_player.predict import Predictor
    from poker_player.sessions import hands_table, replay_steps, stats_data
    from poker_player.web import make_server

    answers = iter(["c"] * 400)
    pr = Practice(Predictor(), 6, 2, seed=5, inp=lambda _: next(answers), out=lambda _: None, save=tmp_path / "r.phhs")
    for _ in range(6):
        pr.play_hand()
    hands = hands_table([tmp_path / "r.phhs"])
    assert [h["hand"] for h in hands] == list(range(1, 7)) and all(len(h["cards"]) == 4 for h in hands)
    d = stats_data([tmp_path / "r.phhs"])
    assert d["hands"] == 6 and abs(d["net_bb"] - sum(h["net_bb"] for h in hands)) < 1e-9
    assert abs(d["series"][-1]["cum_bb"] - d["net_bb"]) < 1e-9 and sum(p["hands"] for p in d["positions"]) == 6
    assert d["has_review"] and d["decisions"] == sum(h["decisions"] for h in hands) > 0
    for h in hands:
        r = replay_steps(tmp_path / "r.phhs", h["hand"])
        assert r["players"][r["you"]] == "You" and r["steps"][0]["text"] == "cards dealt"
        last = r["steps"][-1]
        assert sum(r["steps"][0]["stacks"]) + r["steps"][0]["pot"] == sum(r["start"])    # blinds posted, chips kept
        assert abs(sum(r["net"])) < 1e-6
        assert sum(s["review"] is not None for s in r["steps"]) == h["decisions"]
        assert all(s["text"].startswith("You (") for s in r["steps"] if s["review"])
        assert last["board"] == h["board"]
        assert last["pot"] == 0 and all(abs(a - b) < 1e-9 for a, b in zip(last["stacks"], r["finish"], strict=True))

    srv = make_server(None, None, 0, [str(tmp_path / "*.phhs")])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    get = lambda p: json.loads(urllib.request.urlopen(url + p).read())                 # noqa: E731
    try:
        assert b"<title>Poker Player" in urllib.request.urlopen(url + "/review").read()
        assert get("/api/stats")["hands"] == 6 and len(get("/api/hands")) == 6
        assert get("/api/replay?file=r.phhs&hand=3")["hand"] == 3
        for bad in ("/api/replay?file=r.phhs&hand=99", "/api/replay?file=../r.phhs&hand=1",
                    "/api/replay?file=r.review.jsonl&hand=1"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + bad)
            assert e.value.code == 404
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(url + "/action", data=b'{"cmd": "c"}'))
    finally:
        srv.shutdown()
        srv.server_close()


def test_table_settings_from_the_page(tmp_path):
    """Styles / stacks / delay change from the next hand on the same table (a changed style is a new player);
    bad values are refused with a message; a new table ends the session (summary in the log, its own save file),
    and bad new-table settings leave the current table running. The settings are remembered."""
    from poker_player.practice import RANDOM, Practice
    from poker_player.predict import Predictor
    from poker_player.web import Bridge, Game, make_server

    P = Predictor()
    made = []

    def factory(c, inp, out):
        pr = Practice(P, int(c["players"]), int(c["seat"]), c["site"], c["stakes"], c["stacks"], c["styles"],
                      carry=c["mode"] == "session", seed=len(made), inp=inp, out=out,
                      save=tmp_path / f"t{len(made)}.phhs")
        made.append(pr)
        return pr

    first = {"mode": "practice", "players": 4, "seat": 2, "site": "PS", "stakes": "100NLH",
             "stacks": [100, 80, 120, 100], "styles": [RANDOM, None, "tight-aggressive", None]}
    bridge = Bridge(delay=0.0)
    game = Game(factory(first, bridge.inp, bridge.out), bridge, factory, tmp_path / "settings.json")
    srv = make_server(game, None, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    game.start()

    def get(path):
        return json.loads(urllib.request.urlopen(url + path).read())

    def post(path, body):
        req = urllib.request.Request(url + path, data=json.dumps(body).encode())
        try:
            r = urllib.request.urlopen(req)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def wait(*phases):
        for _ in range(600):
            s = get("/state")
            if s["phase"] in phases:
                return s
            time.sleep(0.05)
        raise AssertionError(f"never reached {phases}")

    try:
        s = wait("action")
        assert [x["style"] for x in s["table"]["seats"]] == ["?", None, "tight-aggressive", "no history"]
        cfg = get("/settings")
        assert cfg["new_tables"] and "maniac" in cfg["options"]["styles"]
        assert cfg["settings"]["styles"] == [RANDOM, None, "tight-aggressive", None]
        assert cfg["settings"]["stacks"] == [100, 80, 120, 100] and cfg["settings"]["seat"] == 2
        assert post("/settings", {"stacks": [100, 80, 0, 100]})[0] == 400                    # refused, nothing queued
        code, r = post("/settings", {"styles": [RANDOM, None, "tight-aggressive", "maniac"],
                                     "stacks": [100, 80, 150, 100], "delay": 0})
        assert code == 200 and r["changes"] == ["Seat 4: a new maniac player", "Seat 3: stack 150 bb"]
        while True:                                                     # finish the hand: changes wait for it
            s = wait("action", "between")
            if s["phase"] == "between":
                break
            assert post("/action", {"cmd": "c"})[0] == 200
        assert post("/action", {"cmd": ""})[0] == 200
        s = wait("action", "between")
        log = "\n".join(game.bridge.lines)
        assert "Seat 4: a new player sits down (maniac)" in log and "Seat 3 stack is now 150 bb" in log
        assert s["table"]["seats"][3]["style"] == "maniac"
        assert get("/settings")["settings"]["stacks"][2] == 150
        assert json.loads((tmp_path / "settings.json").read_text())["styles"][3] == "maniac"
        bad = dict(first, players=1)
        assert post("/settings", {"action": "new", "settings": bad})[0] == 400                 # old table goes on
        assert get("/state")["phase"] in ("action", "between", "busy") and game.gen == 0
        new = {"mode": "session", "players": 3, "seat": 1, "site": "FTP", "stakes": "50NLH",
               "stacks": [100, 100, 40], "styles": [None, "loose-passive", RANDOM], "delay": 0}
        code, r = post("/settings", {"action": "new", "settings": new})
        assert code == 200 and game.gen == 1
        s = wait("action", "between")
        assert s["gen"] == 1 and len(s["table"]["seats"]) == 3 and s["table"]["mode"] == "session"
        log = "\n".join(game.bridge.lines)
        assert "Session over:" in log and "=== New table ===" in log and "FTP" in log.split("=== New table ===")[1]
        assert made[0].save != made[1].save and made[0].save.exists()
        assert get("/settings")["settings"]["styles"] == [None, "loose-passive", RANDOM]
    finally:
        game.bridge.stop()
        srv.shutdown()
        srv.server_close()
