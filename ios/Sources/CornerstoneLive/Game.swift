import Foundation

// The rules of the game, without any Apple framework, so they are tested on Linux (tests/test_game.py).
// Walking lights up squares of the map anywhere on Earth. On a mapped street the camera anchors them, and keystones can be found.

/// A square of Google's S2 grid, level 16: about 150 m wide. The same squares the map tiles use.
enum Square {
    typealias Place = (lat: Double, lon: Double)
    private static let ij = [[0, 1, 3, 2], [0, 2, 3, 1], [3, 2, 0, 1], [3, 1, 0, 2]], turn = [1, 0, 0, 3]  // the inverse of S2.cell
    private static func uv(_ s: Double) -> Double { s >= 0.5 ? (4 * s * s - 1) / 3 : (1 - 4 * (1 - s) * (1 - s)) / 3 }

    static func at(_ lat: Double, _ lon: Double) -> String { S2.token(S2.cell(lat: lat, lon: lon)) }
    /// Corners in order round the square; also of coarser squares.
    static func corners(_ token: String) -> [Place] { points(token, [(0, 0), (1, 0), (1, 1), (0, 1)]) }
    static func centre(_ token: String) -> Place? { points(token, [(0.5, 0.5)]).first }

    private static func points(_ token: String, _ at: [(Double, Double)]) -> [Place] {
        guard token.count <= 16, let c = UInt64(token + String(repeating: "0", count: 16 - token.count), radix: 16), c != 0, c >> 61 < 6 else { return [] }
        let level = 30 - c.trailingZeroBitCount / 2, d = c >> UInt64(2 * (30 - level) + 1), face = Int(d >> UInt64(2 * level)); var o = face & 1, i = 0, j = 0
        for k in stride(from: level - 1, through: 0, by: -1) { let q = Int(d >> UInt64(2 * k) & 3), w = ij[o][q]; i = 2 * i + w >> 1; j = 2 * j + (w & 1); o ^= turn[q] }
        let n = Double(1 << level)
        return at.map { a, b in
            let u = uv((Double(i) + a) / n), v = uv((Double(j) + b) / n)
            let (x, y, z): (Double, Double, Double) = [(1, u, v), (-u, 1, v), (-u, -v, 1), (-1, -v, -u), (v, -1, -u), (v, u, -1)][face]
            return (atan2(z, hypot(x, y)) * 180 / .pi, atan2(y, x) * 180 / .pi)
        }
    }
    static func metres(_ a: Place, _ b: Place) -> Double { let y = (b.lat - a.lat) * 111_195, x = remainder(b.lon - a.lon, 360) * 111_195 * cos((a.lat + b.lat) / 2 * .pi / 180); return hypot(x, y) }
}

struct Stone: Codable, Equatable { var size, seed: Double, gold: Bool, x = 0.0 }

/// A persistent 3D stone cairn anchored to a real street S2 cell at centimetre VPS accuracy.
struct CairnPin: Codable, Equatable, Identifiable {
    var id: String, square: String, lat: Double, lon: Double, up: Double, stones: [Stone], day: String
}

/// Everything the game remembers. It stays on this phone.
struct Save: Codable, Equatable {
    struct Day: Codable, Equatable { var squares = 0, metres = 0.0, keys = 0, locks = 0 }
    var lit: [String: Int] = [:]  // 1: walked, 2: anchored with the camera
    var keys: Set<String> = [], stones: [Stone] = [], waiting: Stone?, metres = 0.0, worst = 0.0, days: [String: Day] = [:]
    var cairns: [CairnPin] = []

    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        lit = try c.decodeIfPresent([String: Int].self, forKey: .lit) ?? [:]
        keys = try c.decodeIfPresent(Set<String>.self, forKey: .keys) ?? []
        stones = try c.decodeIfPresent([Stone].self, forKey: .stones) ?? []
        waiting = try c.decodeIfPresent(Stone.self, forKey: .waiting)
        metres = try c.decodeIfPresent(Double.self, forKey: .metres) ?? 0.0
        worst = try c.decodeIfPresent(Double.self, forKey: .worst) ?? 0.0
        days = try c.decodeIfPresent([String: Day].self, forKey: .days) ?? [:]
        cairns = try c.decodeIfPresent([CairnPin].self, forKey: .cairns) ?? []
    }

    enum News: Equatable { case none, lit, anchored }
    mutating func step(_ square: String, anchored: Bool, day: String) -> News {
        let was = lit[square] ?? 0, now = max(was, anchored ? 2 : 1); guard now > was else { return .none }
        lit[square] = now; if was == 0 { days[day, default: Day()].squares += 1 }; if now == 2 { days[day, default: Day()].locks += 1 }
        return now == 2 ? .anchored : .lit
    }
    /// A walk of 25 m or more earns a stone: longer walks bigger ones, and a keystone puts gold in it.
    mutating func finish(metres m: Double, keys k: Int, worst w: Double, seed: Double) { metres += m; worst = max(worst, w); if m >= 25 { waiting = Stone(size: min(1, 0.55 + m / 3000), seed: seed, gold: k > 0) } }

    /// Place a persistent 3D cairn on a real mapped street S2 cell (updates any existing cairn within 2.5 m).
    @discardableResult
    mutating func dropCairn(at place: Square.Place, up: Double = 0.0, day: String) -> CairnPin {
        let sq = Square.at(place.lat, place.lon)
        let stack = Cairn.pile(stones).isEmpty
            ? [Stone(size: 0.9, seed: 11.3, gold: false), Stone(size: 0.72, seed: 27.9, gold: false), Stone(size: 0.55, seed: 43.1, gold: true)]
            : Cairn.pile(stones)
        let pin = CairnPin(id: "\(sq)-\(Int(place.lat * 1e5))-\(Int(place.lon * 1e5))", square: sq, lat: place.lat, lon: place.lon, up: up, stones: stack, day: day)
        cairns.removeAll { Square.metres(($0.lat, $0.lon), place) < 2.5 }
        cairns.append(pin)
        if cairns.count > 200 { cairns.removeFirst(cairns.count - 200) }
        return pin
    }
}

enum Rules {
    static let slowest = 7.0  // metres a second: faster is a bicycle downhill or a car, and the game stops
    /// A place counts only if it is known well enough to be sure of the square, and at walking or running speed.
    static func counts(error: Double, speed: Double) -> Bool { error > 0 && error <= 30 && speed < slowest }
    static func day(_ d: Date, _ zone: TimeZone = .current) -> String { var c = Calendar(identifier: .gregorian); c.timeZone = zone; let p = c.dateComponents([.year, .month, .day], from: d); func two(_ n: Int) -> String { n < 10 ? "0\(n)" : "\(n)" }; return "\(p.year!)-\(two(p.month!))-\(two(p.day!))" }
    /// The nearest square that is still dark, for the arrows to lead to.
    static func next(from p: Square.Place, lit: [String: Int]) -> String? { S2.around(lat: p.lat, lon: p.lon, metres: 260).filter { lit[$0] == nil }.min { a, b in Square.centre(a).map { Square.metres(p, $0) } ?? .infinity < Square.centre(b).map { Square.metres(p, $0) } ?? .infinity } }
}

enum Cairn {
    struct Shape: Equatable { var x, w, h: Double }
    /// Half width and half height of a stone, by its place in the pile.
    static func shape(_ s: Stone, level: Int) -> Shape { func r(_ k: Double) -> Double { let v = sin((s.seed + k) * 127.1 + 11.7) * 43758.5453; return v - v.rounded(.down) }; let w = max(0.24, (1.02 - Double(level) * 0.085) * (0.8 + 0.28 * s.size) * (0.94 + 0.12 * r(0.9))); return Shape(x: s.x, w: w, h: w * (0.27 + 0.13 * r(0.8))) }
    /// Above every stone, the middle of what it carries must lie over it. Returns the lowest stone that slides off, or nil if the pile stands.
    static func fallsAt(_ p: [Shape]) -> Int? {
        for i in p.indices.dropLast() { let up = p[(i + 1)...], w = up.reduce(0) { $0 + $1.w * $1.w * $1.h }, x = up.reduce(0) { $0 + $1.w * $1.w * $1.h * $1.x } / w; if abs(x - p[i].x) > p[i].w * 0.5 { return i + 1 } }
        return nil
    }
    static let tallest = 9  // then a new cairn is begun
    static func pile(_ all: [Stone]) -> [Stone] { all.isEmpty ? [] : Array(all.suffix((all.count - 1) % tallest + 1)) }
}

enum Keystone {
    static let eye = 1.4  // metres from the ground to the camera that made the map
    /// The corner to find in a square: where most of the map's points stand together on something 1.2 to 3 m over the ground and 5 to 19 m from the
    /// street. So it is never in the sky, never on the road, and always something the camera has seen. points, cameras: metres east, north, up.
    static func pick(points: [[Double]], cameras: [[Double]]) -> [Double]? {
        guard !cameras.isEmpty else { return nil }
        struct Box: Hashable { let x, y, z: Int }; var boxes: [Box: [Int]] = [:]
        for (i, p) in points.enumerated() {
            var near = Double.infinity, ground = 0.0; for c in cameras { let d = (p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]); if d < near { near = d; ground = c[2] - eye } }
            let h = p[2] - ground; if h > 1.2, h < 3, near > 25, near < 361 { boxes[Box(x: Int((p[0] / 0.8).rounded(.down)), y: Int((p[1] / 0.8).rounded(.down)), z: Int((p[2] / 0.8).rounded(.down))), default: []].append(i) }
        }
        guard let best = boxes.values.filter({ $0.count >= 4 }).max(by: { ($0.count, -$0[0]) < ($1.count, -$1[0]) }) else { return nil }  // the same one on every phone
        return (0..<3).map { k in best.reduce(0) { $0 + points[$1][k] } / Double(best.count) }
    }
}

enum Guide {
    /// Which way to turn: -1 left, 1 right, 0 if it is on the screen. Degrees; half: half the camera's width.
    static func side(toward: Double, facing: Double, half: Double) -> Int { let d = remainder(toward - facing, 360); return abs(d) <= half ? 0 : d < 0 ? -1 : 1 }
    /// The point of a route to walk to now: a few metres on from the place on it that is nearest to you.
    static func ahead(_ line: [Square.Place], from p: Square.Place, reach: Double = 14) -> Square.Place? {
        guard line.count > 1 else { return line.first }; let kx = 111_195 * cos(p.lat * .pi / 180), q = line.map { ((($0.lon - p.lon) * kx), ($0.lat - p.lat) * 111_195) }; var best = Double.infinity, leg = 0, part = 0.0
        for i in 0..<q.count - 1 { let dx = q[i + 1].0 - q[i].0, dy = q[i + 1].1 - q[i].1, l = dx * dx + dy * dy, t = l == 0 ? 0 : min(1, max(0, -(q[i].0 * dx + q[i].1 * dy) / l)), d = hypot(q[i].0 + t * dx, q[i].1 + t * dy); if d < best { best = d; leg = i; part = t } }
        var left = reach; for i in leg..<q.count - 1 { let a = i == leg ? part : 0, l = hypot(q[i + 1].0 - q[i].0, q[i + 1].1 - q[i].1), rest = l * (1 - a); if rest >= left, l > 0 { let t = a + left / l; return (line[i].lat + t * (line[i + 1].lat - line[i].lat), line[i].lon + t * (line[i + 1].lon - line[i].lon)) }; left -= rest }
        return line.last
    }
}

/// What became of one photo.
enum Outcome: String, Codable, CaseIterable {
    case sure, unsure, miss, unmapped, offline, models, broken
    /// From the runner's answer and its words.
    static func of(found: Bool, sure: Bool, words: String) -> Outcome {
        if sure { return .sure }; if found { return .unsure }
        if words.hasPrefix("This area") { return .unmapped }; if words.hasPrefix("Map download") { return .offline }; if words.hasPrefix("Add ") { return .models }
        return words.contains("failed") ? .broken : .miss
    }
}

/// Counts for one walk, kept apart by square, so that a report says what fails and where the map has gone out of date. No place finer than a square of the
/// public map, no time finer than the day, no route, no order, no name or number for the person or the phone.
struct Tally {
    struct Cell: Codable, Equatable { var cell, map, light: String; var asked = 0, sure = 0, unsure = 0, ms = 0; var first: Int? = nil }
    struct Report: Codable, Equatable { var v = 1; var app, phone, day: String; var cells: [Cell]; var fails: [String: Int] }
    private var cells: [String: Cell] = [:], times: [String: [Double]] = [:], fails: [String: Int] = [:], began: [String: Double] = [:]

    mutating func saw(_ o: Outcome, square: String, map: String, dark: Bool, ms: Double, at t: Double) {
        guard o == .sure || o == .unsure || o == .miss else { fail(o.rawValue); return }
        guard !map.isEmpty else { return }  // only squares of the public map
        let light = dark ? "dark" : "day", k = square + light; var c = cells[k] ?? Cell(cell: square, map: map, light: light); if began[k] == nil { began[k] = t }
        c.asked += 1; if o == .sure { c.sure += 1; if c.first == nil { c.first = Int(max(0, t - began[k]!).rounded()) } }; if o == .unsure { c.unsure += 1 }
        times[k, default: []].append(ms); let s = times[k]!.sorted(); c.ms = Int(s[s.count / 2].rounded()); cells[k] = c
    }
    mutating func fail(_ what: String) { fails[what, default: 0] += 1 }
    /// Empty if there is nothing to say. Squares are sorted by name, not by when they were walked. A very long walk makes several, since the server takes 60 squares at a time.
    func reports(app: String, phone: String, day: String) -> [Report] {
        let all = cells.values.sorted { ($0.cell, $0.light) < ($1.cell, $1.light) }; guard !all.isEmpty || !fails.isEmpty else { return [] }
        return stride(from: 0, to: max(1, all.count), by: 60).map { Report(app: app, phone: phone, day: day, cells: Array(all[$0..<min($0 + 60, all.count)]), fails: $0 == 0 ? fails : [:]) }
    }
}

/// The app's words in the phone's language. Add or correct one in ios/strings.json.
enum Words {
    /// The best language there is for a list like ["zh-Hant-TW", "en-GB"].
    static func pick(_ wanted: [String], from have: Set<String> = Set(Strings.all.keys)) -> String {
        for w in wanted { let p = w.replacingOccurrences(of: "_", with: "-").split(separator: "-").map(String.init); guard let l = p.first?.lowercased() else { continue }
            if l == "zh" { return p.contains("Hant") || (!p.contains("Hans") && !Set(p).isDisjoint(with: ["TW", "HK", "MO"])) ? "zh-Hant" : "zh-Hans" }
            let old = ["iw": "he", "in": "id"][l] ?? l; if have.contains(old) { return old } }
        return "en"
    }
    private static let place = Dictionary(uniqueKeysWithValues: Strings.keys.enumerated().map { ($1, $0) })
    static func text(_ key: String, _ n: String = "", in language: String) -> String { guard let i = place[key] else { return key }; return (Strings.all[language] ?? Strings.all["en"]!)[i].replacingOccurrences(of: "{n}", with: n) }
}
