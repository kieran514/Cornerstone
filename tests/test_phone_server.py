"""Photos sent to the PC, with a stand-in for the map: answers, what is kept, and what is refused. And the page's go-between on the home server."""
import json, subprocess, sys, time, types
import cv2, numpy as np, pytest
import schemas as sc
from conftest import ROOT, ask
JPG = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8))[1].tobytes(); H = {"X-Lat": "50", "X-Lon": "0", "X-Accuracy": "5", "X-Fov": "63", "X-Session": "app-1", "X-Record": "1", "X-Meta": '{"speed": 1.3}'}


class Map:
    """Answers n corners, most if asked with the right lens."""
    def __init__(self, n=80, lens=None): self.have, self.n, self.lens, self.asked, self.agreed = [1], n, lens, [], []
    def area(self, *a): return self

    def locate(self, im, lat, lon, fov, error):
        self.asked.append((im.shape, lat, lon, fov, error)); n = int(self.n * np.exp(-(((fov - self.lens) / 8) ** 2))) if self.lens else self.n
        if n < 12: return None, None, n, 9
        T = np.eye(4); T[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]; T[:3, 3] = [3, 4, 1.6]; self.agreed = [(T, T[:3, 3] + np.random.default_rng(1).normal(0, 5, (300, 3)))]; return (50.00001, 0.00002, 101.5), T, n, 1


def test_sure(serve): port, _ = serve(Map()); c, d = ask(port, "POST", "/locate", JPG, H); assert c == 200 and sc.PhotoAnswer(**d) and d["found"] and d["sure"] and d["corners"] == 80 and d["yaw"] == 0 and d["fov"] == 63 and 50 < len(d["points"]) <= 160
def test_unsure(serve): port, _ = serve(Map(15)); d = ask(port, "POST", "/locate", JPG, H)[1]; assert sc.PhotoAnswer(**d) and d["found"] and not d["sure"]
def test_not_found(serve): port, _ = serve(Map(3)); d = ask(port, "POST", "/locate", JPG, H)[1]; assert sc.PhotoAnswer(**d) and not d["found"] and "lat" not in d


def test_points_are_in_the_cameras_axes(serve): m = Map(); port, _ = serve(m); d = ask(port, "POST", "/locate", JPG, H)[1]; T, X = m.agreed[0]; p = np.array(d["points"]) @ T[:3, :3].T + T[:3, 3]; assert np.min(np.linalg.norm(p[:, None] - X[None], axis=2), 1).max() < 0.02


@pytest.mark.parametrize("acc,error", [("1", 40), ("30", 60), ("5000", 100)])
def test_the_search_grows_with_the_gps_error(serve, acc, error): m = Map(); port, _ = serve(m); ask(port, "POST", "/locate", JPG, H | {"X-Accuracy": acc}); assert m.asked[0][4] == error


def test_the_lens_is_found_when_the_browser_does_not_say(serve):
    m = Map(100, lens=69.0); port, _ = serve(m); h = {k: v for k, v in H.items() if k != "X-Fov"}
    for _ in range(3): d = ask(port, "POST", "/locate", JPG, h)[1]
    assert abs(d["fov"] - 69) < 1.5


def test_photos_are_kept_only_if_asked(serve):
    port, home = serve(Map()); ask(port, "POST", "/locate", JPG, H | {"X-Record": "0"}); assert not list(home.iterdir()); ask(port, "POST", "/locate", JPG, H); assert (home / "app-1/00002.jpg").read_bytes() == JPG
    r = json.loads((home / "app-1/answers.jsonl").read_text()); assert r["gps"] == [50, 0, 5] and json.loads(r["meta"])["speed"] == 1.3 and sc.KeptAnswer(**r)


def test_session_names_cannot_leave_the_folder(serve): port, home = serve(Map()); ask(port, "POST", "/locate", JPG, H | {"X-Session": "../../etc/x"}); assert [p.name for p in home.iterdir()] == ["etcx"]
def test_large_photos_are_made_smaller(serve): m = Map(); port, _ = serve(m); ask(port, "POST", "/locate", cv2.imencode(".jpg", np.zeros((1440, 1920, 3), np.uint8))[1].tobytes(), H); assert m.asked[0][0] == (960, 1280, 3)


@pytest.mark.parametrize("body,h", [(b"not a photo", {}), (JPG[:200], {}), (cv2.imencode(".jpg", np.zeros((50, 50, 3), np.uint8))[1].tobytes(), {}), (JPG, {"X-Lat": "95"}), (JPG, {"X-Lon": "nan"}), (JPG, {"X-Accuracy": ""}), (JPG, {"X-Fov": "5"})])
def test_bad_photos_are_refused(serve, body, h): m = Map(); port, home = serve(m); c, d = ask(port, "POST", "/locate", body, H | h); assert c == 400 and d["error"] and not m.asked and not list(home.iterdir()); assert ask(port, "GET", "/health")[0] == 200


def test_a_full_gpu_is_said_and_survived(serve, ps):
    m = Map(); port, _ = serve(m); good = m.locate
    def full(*a, **k): raise ps.torch.cuda.OutOfMemoryError("full")
    m.locate = full; assert ask(port, "POST", "/locate", JPG, H)[0] == 503; m.locate = good; assert ask(port, "POST", "/locate", JPG, H)[0] == 200


@pytest.fixture
def pi(serve):
    import socket
    m = Map(); pc, _ = serve(m); s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); p = subprocess.Popen([sys.executable, str(ROOT / "phone/serve.py"), str(port), f"http://127.0.0.1:{pc}"])
    for _ in range(100):
        try: ask(port, "GET", "/vps"); break
        except OSError: time.sleep(0.05)
    yield port, m; p.kill(); p.wait()


def test_the_go_between(pi):
    port, m = pi; assert b"<html" in ask(port, "GET", "/vps")[1].lower() or b"<!doctype" in ask(port, "GET", "/vps")[1].lower(); assert ask(port, "GET", "/vps/health")[1]["ok"]; c, d = ask(port, "POST", "/vps/locate", JPG, H); assert c == 200 and sc.PhotoAnswer(**d) and m.asked[0][1:3] == (50, 0)
    assert ask(port, "POST", "/vps/locate", JPG, H | {"X-Lat": "95"})[0] == 400; assert ask(port, "GET", "/etc/passwd")[0] == 404; assert ask(port, "POST", "/vps/other", JPG, H)[0] == 400
