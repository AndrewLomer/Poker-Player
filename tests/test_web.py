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
