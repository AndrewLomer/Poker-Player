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
    finally:
        srv.shutdown()
        srv.server_close()
