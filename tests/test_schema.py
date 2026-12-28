"""The data format: good data passes, each kind of damage is named, and app, web page, server and mapping agree on it."""
import json, re
import pytest
import schemas as sc
from pydantic import ValidationError
from conftest import ROOT, make_recording
SW = ROOT / "ios/Sources/CornerstoneLive"
GOOD = dict(found=True, sure=True, corners=80, passes=1, fov=63.0, ms=61, lat=50.0, lon=0.0, height=100.0, yaw=90.0, pitch=1.0, points=[[1.0, 2.0, 3.0]])


@pytest.fixture
def rec(tmp_path): return make_recording(tmp_path / "street-2026-01-02-10-00-00")


def test_good_recording(rec): assert sc.recording(rec) == ([], [])


@pytest.mark.parametrize("f", sc.FILES)
def test_missing_file(rec, f): (rec / f).unlink(); assert sc.recording(rec)[0] == [f"{f} is missing"]


@pytest.mark.parametrize("f,old,new,said", [
    ("frames.csv", "t,x,y,z", "t,y,x,z", "columns"), ("frames.csv", "\n1.0000,", "\nabc,", "cannot be read"), ("frames.csv", "\n1.0000,", "\n0.5000,", "forward"), ("frames.csv", "\n1.0000,", "\nnan,", "finite"), ("frames.csv", "\n1.0000,", "\n-1,", "greater"),
    ("frames.csv", "\n1.0000,1.3000,0,0,0,0,0,1,", "\n1.0000,1.3000,0,0,0,0,0,0.5,", "unit quaternion"), ("frames.csv", "\n1.0000,1.3000,0,0,0,0,0,1,1500,", "\n1.0000,1.3000,0,0,0,0,0,1,3,", "fx Input should be greater"), ("frames.csv", "\n1.0000,1.3000,", "\n1.0000,1,3000,", "cannot be read"),
    ("gps.csv", "\n3,50.0", "\n3,500", "lat Input should be less"), ("gps.csv", "accuracy,vertical", "acc,vertical", "columns"), ("info.json", "1920", "\"1920\"", "width: Input should be a valid integer"), ("info.json", "true", "1", "sideways: Input should be a valid boolean"), ("info.json", "\"height\": 1440, ", "", "height: Field required"), ("info.json", "{", "", "Invalid JSON"), ("info.json", "\"version\": 1", "\"version\": 2", "version"), ("info.json", "{", "{\"colour\": 1, ", "Extra inputs")])
def test_damage_is_named(rec, f, old, new, said): s = (rec / f).read_text(); assert old in s; (rec / f).write_text(s.replace(old, new, 1)); bad, _ = sc.recording(rec); assert bad and any(said in b for b in bad), bad


@pytest.mark.parametrize("change,said", [(lambda d: (d / "frames.csv").open("a").write("10.0,1.2"), "cut off"), (lambda d: (d / "gps.csv").write_text(",".join(sc.GpsRow.model_fields) + "\n"), "no usable GPS"), (lambda d: (d / "gps.csv").write_text((d / "gps.csv").read_text().replace(",100,5,8", ",100,60,80")), "GPS was poor"),
    (lambda d: (d / "frames.csv").write_text((d / "frames.csv").read_text().replace("1500,1500,1\n", "1500,1500,0\n", 100)), "not tracking"), (lambda d: (d / "info.json").write_text((d / "info.json").read_text().replace('"seconds": 10', '"seconds": 60')), "disagree"),
    (lambda d: (d / "frames.csv").write_text("\n".join(l for i, l in enumerate((d / "frames.csv").read_text().split("\n")) if not 100 < i < 130)), "stands still")])
def test_survivable_problems_are_only_warnings(rec, change, said): change(rec); bad, warn = sc.recording(rec); assert not bad and any(said in w for w in warn), (bad, warn)


def test_too_short(tmp_path): assert "at least 5 s" in sc.recording(make_recording(tmp_path / "street-2026-01-02-10-00-01", seconds=3))[0][0]
def test_good_answers(): sc.PhotoAnswer(**GOOD); sc.PhotoAnswer(found=False, sure=False, corners=0, passes=9, fov=63.0, ms=200)


@pytest.mark.parametrize("d", [GOOD | dict(lat=200.0), GOOD | dict(sure=1), GOOD | dict(corners="80"), GOOD | dict(yaw=float("nan")), GOOD | dict(points=[[1, 2]]), GOOD | dict(points=[[1, 2, float("inf")]]), {k: v for k, v in GOOD.items() if k != "lat"}, {k: v for k, v in GOOD.items() if k != "found"}, GOOD | dict(found=False), GOOD | dict(extra=1)])
def test_bad_answers(d):
    with pytest.raises(ValidationError): sc.PhotoAnswer(**d)


@pytest.mark.parametrize("h", [{}, {"X-Lat": "50", "X-Lon": "0"}, {"X-Lat": "91", "X-Lon": "0", "X-Accuracy": "5"}, {"X-Lat": "nan", "X-Lon": "0", "X-Accuracy": "5"}, {"X-Lat": "50", "X-Lon": "x", "X-Accuracy": "5"}, {"X-Lat": "50", "X-Lon": "0", "X-Accuracy": "-5"}, {"X-Lat": "50", "X-Lon": "0", "X-Accuracy": "5", "X-Fov": "500"}])
def test_bad_requests(h):
    with pytest.raises(ValidationError): sc.PhotoRequest.read(h)


def test_good_request(): a = sc.PhotoRequest.read({"X-Lat": "50", "X-Lon": "-1.5", "X-Accuracy": "5", "X-Fov": "", "Host": "x"}); assert (a.lat, a.lon, a.accuracy, a.fov) == (50, -1.5, 5, None)


# The same names in every program
def test_app_and_web_page_send_the_headers_the_server_reads():
    app, page = set(re.findall(r'"(X-[A-Za-z]+)"', (SW / "Tracker.swift").read_text(encoding="utf-8"))), set(re.findall(r"X-[A-Za-z]+", (ROOT / "phone/index.html").read_text(encoding="utf-8"))); F = sc.PhotoRequest.model_fields.values(); server = {f.alias for f in F}; needed = {f.alias for f in F if f.is_required()}
    assert needed <= app <= server and needed <= page <= server


def test_app_reads_only_what_the_server_answers():
    reply = re.search(r"struct Reply: Decodable \{ var ([^}]*)\}", (SW / "Tracker.swift").read_text(encoding="utf-8"))[1]; names = set(re.findall(r"(\w+):", reply)); assert "found" in names and names <= set(sc.PhotoAnswer.model_fields) | {"error"}


def test_app_writes_the_columns_the_mapping_reads():
    s = (SW / "Logic.swift").read_text(encoding="utf-8"); assert f'frames = "{",".join(sc.FrameRow.model_fields)}"' in s and f'gps = "{",".join(sc.GpsRow.model_fields)}"' in s and "all = " + json.dumps(list(sc.FILES)) in s


def test_app_asks_for_what_it_uses():
    import plistlib; p = plistlib.loads((ROOT / "ios/Info.plist").read_bytes()); assert p["NSCameraUsageDescription"] and p["NSLocationWhenInUseUsageDescription"] and p["UIFileSharingEnabled"] and "UIInterfaceOrientationPortrait" in p["UISupportedInterfaceOrientations"]
