"""One word list for the iOS app. Edit ios/strings.json, then run: python tools/strings.py
Writes ios/Sources/CornerstoneLive/Strings.swift and ios/Languages/*.lproj (the two permission questions iOS asks)."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; NOTE = "Made by tools/strings.py from ios/strings.json. Do not edit."


def load(path=ROOT / "ios/strings.json"):
    d = json.loads(Path(path).read_text()); keys = d.pop("keys"); assert len(set(keys)) == len(keys), "a key is there twice"
    for lang, words in d.items():
        assert len(words) == len(keys), f"{lang}: {len(words)} texts, {len(keys)} keys"
        for k, en, w in zip(keys, d["en"], words):
            assert w.strip(), f"{lang}.{k} is empty"; assert re.findall(r"\{\w+\}", en) == re.findall(r"\{\w+\}", w), f"{lang}.{k}: placeholders differ from English"
    return keys, d


def main():
    keys, d = load(); q = lambda s: json.dumps(s, ensure_ascii=False)
    rows = ",\n".join(f"        {q(l)}: [{', '.join(map(q, w))}]" for l, w in sorted(d.items()))
    (ROOT / "ios/Sources/CornerstoneLive/Strings.swift").write_text(f"// {NOTE}\nenum Strings {{\n    static let keys = [{', '.join(map(q, keys))}]\n    static let all: [String: [String]] = [\n{rows}\n    ]\n}}\n")
    for l, w in d.items():
        t = dict(zip(keys, w)); p = ROOT / f"ios/Languages/{l}.lproj"; p.mkdir(parents=True, exist_ok=True)
        (p / "InfoPlist.strings").write_text(f"/* {NOTE} */\nNSCameraUsageDescription = {q(t['cam_why'])};\nNSLocationWhenInUseUsageDescription = {q(t['loc_why'])};\n")
    print(len(d), "languages,", len(keys), "texts")


if __name__ == "__main__": main()
