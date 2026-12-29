import Foundation
// Runs one rule of Game.swift per input line and prints its answer (tests/test_game.py).
var save = Save(), tally = Tally(), fusion = Fusion()
func json<T: Encodable>(_ v: T) -> String { let e = JSONEncoder(); e.outputFormatting = .sortedKeys; return String(data: try! e.encode(v), encoding: .utf8)! }
while let l = readLine() {
    let q = l.split(separator: " ").map(String.init), x = q.dropFirst().map { Double($0) ?? .nan }
    switch q[0] {
    case "at": print(Square.at(x[0], x[1]))
    case "corners": print(Square.corners(q[1]).map { "\($0.lat) \($0.lon)" }.joined(separator: " "))
    case "centre": let c = Square.centre(q[1]); print(c.map { "\($0.lat) \($0.lon)" } ?? "none")
    case "step": print(save.step(q[1], anchored: q[2] == "1", day: q[3]))
    case "finish": save.finish(metres: x[0], keys: Int(x[1]), worst: x[2], seed: x[3]); print(json(save))
    case "counts": print(Rules.counts(error: x[0], speed: x[1]))
    case "day": print(Rules.day(Date(timeIntervalSince1970: x[0]), TimeZone(identifier: q[2])!))
    case "next": print(Rules.next(from: (x[0], x[1]), lit: Dictionary(uniqueKeysWithValues: q.dropFirst(3).map { ($0, 1) })) ?? "none")
    case "falls": print(Cairn.fallsAt(stride(from: 0, to: x.count, by: 3).map { .init(x: x[$0], w: x[$0 + 1], h: x[$0 + 2]) }) ?? -1)
    case "pile": print(Cairn.pile((0..<Int(x[0])).map { Stone(size: 1, seed: Double($0), gold: false) }).map { "\(Int($0.seed))" }.joined(separator: " "))
    case "shape": let s = Cairn.shape(Stone(size: x[0], seed: x[1], gold: false), level: Int(x[2])); print(s.w, s.h)
    case "key":  // a real tile: where its keystone is, in the tile's own metres
        guard let c = MobileCell(bytes: try! Data(contentsOf: URL(fileURLWithPath: q[1]))) else { print("bad"); break }
        let p = (0..<c.nPts).map { i in (0..<3).map { Double(c.xyzQ[i * 3 + $0]) * c.step } }, v = (0..<c.nViews).map { i in [3, 7, 11].map { Double(c.c2w[i * 16 + $0]) } }
        print(Keystone.pick(points: p, cameras: v).map { $0.map { String($0) }.joined(separator: " ") } ?? "none")
    case "side": print(Guide.side(toward: x[0], facing: x[1], half: x[2]))
    case "ahead": let p = stride(from: 3, to: x.count, by: 2).map { (lat: x[$0], lon: x[$0 + 1]) }; print(Guide.ahead(p, from: (x[0], x[1]), reach: x[2]).map { "\($0.lat) \($0.lon)" } ?? "none")
    case "outcome": print(Outcome.of(found: q[1] == "1", sure: q[2] == "1", words: q.dropFirst(3).joined(separator: " ")))
    case "saw": tally.saw(Outcome(rawValue: q[1])!, square: q[2], map: q[3] == "-" ? "" : q[3], dark: q[4] == "1", ms: x[4], at: x[5]); print("ok")
    case "report": let r = tally.reports(app: "1.0", phone: "iPhone17,1", day: "2026-12-29"); print(r.isEmpty ? "none" : r.map(json).joined(separator: "|")); tally = Tally()
    case "words": print(Words.pick(q[1].split(separator: ",").map(String.init)))
    case "text": print(Words.text(q[1], "7 m", in: q[2]))
    case "V": fusion.moved(Vio(a: x[1], b: x[2], up: x[3], yaw: x[4]), t: x[0])
    case "P": fusion.sawVPS(lat: x[0], lon: x[1], up: x[2], yaw: x[3], corners: Int(x[4]), at: Vio(a: x[5], b: x[6], up: x[7], yaw: x[8]))
    case "place": print(fusion.vio(lat: x[0], lon: x[1], up: x[2]).map { "\($0.a) \($0.b) \($0.up)" } ?? "none")
    default: print("?")
    }
}
