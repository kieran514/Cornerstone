import Foundation

// Joins the phone's own tracking (VIO: smooth, true to scale, arbitrary start and direction) with GPS and with positions found from photos (VPS).
// What is estimated is one turn and one shift that lay the VIO path on the map, so the position moves at the speed of VIO and never waits for the network.
// No Apple frameworks here: it is tested on Linux (ios/test).

struct Local: Equatable { var e, n, up: Double }

struct Frame0 {  // metres east and north of a first position
    let lat, lon, kn, ke: Double
    init(lat: Double, lon: Double) {
        self.lat = lat; self.lon = lon
        let s = sin(lat * .pi / 180), w = 1 - 6.69437999014e-3 * s * s
        kn = .pi / 180 * 6378137 * (1 - 6.69437999014e-3) / (w * w.squareRoot()); ke = .pi / 180 * 6378137 * cos(lat * .pi / 180) / w.squareRoot()
    }
    func local(_ la: Double, _ lo: Double, _ up: Double) -> Local { Local(e: (lo - lon) * ke, n: (la - lat) * kn, up: up) }
    func world(_ p: Local) -> (lat: Double, lon: Double) { (lat + p.n / kn, lon + p.e / ke) }
}

struct Vio { var a, b, up, yaw: Double }  // a, b: level metres in VIO's own axes; yaw: clockwise from b, radians

final class Fusion {
    enum Source: String { case none = "Waiting for GPS", gps = "GPS only", vio = "VIO and GPS", vps = "VPS and VIO" }
    struct Answer { var p: Local, yaw: Double?, error: Double, source: Source, sinceFix: Double }
    private struct Seen { var v: Vio, p: Local, yaw: Double?, sd, walked: Double, corners = 0, time = 0.0 }

    private(set) var origin: Frame0?
    private var gps: [Seen] = [], fixes: [Seen] = [], walked = 0.0, clock = 0.0, last: Vio?, turn: (c: Double, s: Double, mean: (a: Double, b: Double, up: Double), to: Local)?, source = Source.none, lastGPS: (p: Local, sd: Double)?, height: Double?, lastGood: Double?, visualRMS = 0.25
    private(set) var agreeing = 0
    static let alone = 50  // corners a photo needs to be believed before a second one agrees

    func reset() { gps = []; fixes = []; turn = nil; last = nil; walked = 0; clock = 0; height = nil; lastGood = nil; visualRMS = 0.25; agreeing = 0; source = lastGPS == nil ? .none : .gps }

    /// A new session, perhaps in another town: forget everything.
    func clear() { origin = nil; lastGPS = nil; reset() }

    func moved(_ v: Vio, t: Double? = nil) { if let l = last { walked += hypot(v.a - l.a, v.b - l.b) }; if let t { clock = t }; last = v }

    func sawGPS(lat: Double, lon: Double, accuracy: Double, at v: Vio?) {
        guard accuracy > 0, accuracy < 100 else { return }
        if origin == nil { origin = Frame0(lat: lat, lon: lon) }
        let p = origin!.local(lat, lon, 0); lastGPS = (p, accuracy)
        if let v { gps.append(Seen(v: v, p: p, yaw: nil, sd: max(3, accuracy), walked: walked, time: clock)); gps.removeAll { walked - $0.walked > 300 || (clock > 0 && clock - $0.time > 300) }; if gps.count > 400 { gps.removeFirst() } }
        solve()
    }

    /// A sure photo answer, with where VIO was when the photo was taken. yaw in degrees clockwise from north.
    func sawVPS(lat: Double, lon: Double, up: Double, yaw: Double, corners: Int, at v: Vio) {
        if origin == nil { origin = Frame0(lat: lat, lon: lon) }
        fixes.append(Seen(v: v, p: origin!.local(lat, lon, up), yaw: yaw * .pi / 180, sd: corners >= 60 ? 0.15 : 0.3, walked: walked, corners: corners, time: clock)); fixes.removeAll { walked - $0.walked > 150 || (clock > 0 && clock - $0.time > 180) }; if fixes.count > 60 { fixes.removeFirst() }
        solve()
    }

    /// Photo answers that VIO says belong together: the largest group wins, newer ones count more. A wrong street or a jump has nobody to agree with:
    /// a photo on its own never outweighs photos that agree, however old, and counts only if it is the only one and a strong one.
    private func group() -> [Seen] {
        var best: [Seen] = [], most = 0.0
        for h in fixes {
            let t = h.v.yaw - h.yaw!, c = cos(t), s = sin(t), a = fixes.filter { f in
                let da = f.v.a - h.v.a, db = f.v.b - h.v.b, far = hypot(da, db), off = hypot(h.p.e + c * da - s * db - f.p.e, h.p.n + s * da + c * db - f.p.n), dy = f.v.yaw - f.yaw! - t
                return off < 0.8 + 0.04 * far && abs(atan2(sin(dy), cos(dy))) < 0.07 }
            guard a.count > 1 || (fixes.count == 1 && h.corners >= Self.alone) else { continue }
            let w = a.reduce(0) { $0 + exp(-(walked - $1.walked) / 40) }; if w > most { most = w; best = a }
        }
        return best
    }

    private func solve() {
        let good = group(); agreeing = good.count; lastGood = good.map(\.walked).max()
        var sw = 0.0, a = 0.0, b = 0.0, u = 0.0, e = 0.0, n = 0.0, up = 0.0, suw = 0.0
        func weight(_ s: Seen, _ vps: Bool) -> Double {
            let dt = clock > 0 ? max(0, clock - s.time) : 0
            return vps ? exp(-(walked - s.walked) / 25 - dt / 120) / (s.sd * s.sd) : exp(-(walked - s.walked) / 150 - dt / 240) / (s.sd * s.sd * 25)
        }
        let all = good.map { ($0, weight($0, true), true) } + gps.map { ($0, weight($0, false), false) }
        for (s, w, v) in all { sw += w; a += w * s.v.a; b += w * s.v.b; e += w * s.p.e; n += w * s.p.n; if v { suw += w; u += w * s.v.up; up += w * s.p.up } }
        guard sw > 0 else { source = lastGPS == nil ? .none : .gps; return }
        a /= sw; b /= sw; e /= sw; n /= sw
        var C = 0.0, S = 0.0, known = 0.0
        for (s, w, _) in all {
            let x = s.v.a - a, y = s.v.b - b, X = s.p.e - e, Y = s.p.n - n; C += w * (x * X + y * Y); S += w * (x * Y - y * X); known += w * (x * x + y * y)
            if let h = s.yaw { let k = exp(-(walked - s.walked) / 25) / (0.012 * 0.012), t = s.v.yaw - h; C += k * cos(t); S += k * sin(t); known += k }  // photo directions: 0.7 degrees
        }
        guard known > 16, hypot(C, S) > 0 else { turn = nil; source = .gps; return }  // direction known to about 15 degrees or better, else GPS alone is safer
        // Direction gains from a long stretch, position does not (VIO's length can be 1% off): the shift comes from the last few metres of photos.
        let r = hypot(C, S), newest = good.map(\.walked).max() ?? walked, since = walked - newest; sw = 0; a = 0; b = 0; e = 0; n = 0
        for (s, w, v) in all { let k = v ? exp(-(newest - s.walked) / 6) / (s.sd * s.sd + 9e-4 * since * since) : w; sw += k; a += k * s.v.a; b += k * s.v.b; e += k * s.p.e; n += k * s.p.n }
        turn = (C / r, S / r, (a / sw, b / sw, 0), Local(e: e / sw, n: n / sw, up: 0)); if suw > 0 { height = (up - u) / suw }
        if good.count >= 2, let t = turn {
            var sq = 0.0
            for f in good {
                let x = f.v.a - t.mean.a, y = f.v.b - t.mean.b
                let de = (t.to.e + t.c * x - t.s * y) - f.p.e, dn = (t.to.n + t.s * x + t.c * y) - f.p.n
                sq += de * de + dn * dn
            }
            let rms = (sq / Double(good.count)).squareRoot()
            visualRMS = max(good.count >= 3 ? 0.04 : 0.08, min(1.5, rms))
        } else {
            visualRMS = 0.25
        }
        source = good.isEmpty ? .vio : .vps
    }

    /// Position now. Call it as often as VIO gives a pose.
    func now() -> Answer? {
        let since = lastGood.map { walked - $0 } ?? .infinity
        guard let t = turn, let v = last else { return lastGPS.map { Answer(p: $0.p, yaw: nil, error: $0.sd, source: .gps, sinceFix: since) } }
        let x = v.a - t.mean.a, y = v.b - t.mean.b, p = Local(e: t.to.e + t.c * x - t.s * y, n: t.to.n + t.s * x + t.c * y, up: height.map { v.up + $0 } ?? 0)
        let vps = source == .vps && since < 100, err = vps ? hypot(visualRMS, 0.025 * since) : lastGPS?.sd ?? 10
        return Answer(p: p, yaw: v.yaw - atan2(t.s, t.c), error: err, source: vps ? .vps : .vio, sinceFix: since)
    }
}
