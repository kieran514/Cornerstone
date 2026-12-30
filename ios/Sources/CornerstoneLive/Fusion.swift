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
    enum Source: String { case none = "Waiting for GPS", gps = "GPS only", vio = "VIO and GPS", compass = "OSM Compass", vps = "VPS and VIO" }
    struct Answer { var p: Local, yaw: Double?, error: Double, source: Source, sinceFix: Double }
    private struct Seen { var v: Vio, p: Local, yaw: Double?, sd, walked: Double, corners = 0, time = 0.0, yawSD = 0.012, varE: Double? = nil, covEN: Double = 0.0, varN: Double? = nil }

    private(set) var origin: Frame0?
    private var gps: [Seen] = [], fixes: [Seen] = [], compassFixes: [Seen] = [], walked = 0.0, clock = 0.0, last: Vio?, turn: (c: Double, s: Double, mean: (a: Double, b: Double, up: Double), to: Local)?, source = Source.none, lastGPS: (p: Local, sd: Double)?, height: Double?, lastGood: Double?, lastCompass: Double?, visualRMS = 0.25, compassRMS = 4.5
    private(set) var agreeing = 0
    static let alone = 50  // corners a photo needs to be believed before a second one agrees

    func reset() { gps = []; fixes = []; compassFixes = []; turn = nil; last = nil; walked = 0; clock = 0; height = nil; lastGood = nil; lastCompass = nil; visualRMS = 0.25; compassRMS = 4.5; agreeing = 0; source = lastGPS == nil ? .none : .gps }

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
        fixes.append(Seen(v: v, p: origin!.local(lat, lon, up), yaw: yaw * .pi / 180, sd: corners >= 60 ? 0.15 : 0.3, walked: walked, corners: corners, time: clock, yawSD: 0.012)); fixes.removeAll { walked - $0.walked > 150 || (clock > 0 && clock - $0.time > 180) }; if fixes.count > 60 { fixes.removeFirst() }
        solve()
    }

    /// Tier-2 fallback fix from Cornerstone-Compass v3 (OSM Neural BEV) when VPS cannot lock.
    /// Accepts optional calibrated 2x2 spatial covariance `(varE, covEN, varN)` so straight-road
    /// lateral precision combines cleanly with turns/junctions without overconfidence.
    /// Automatically ignored whenever Tier-1 centimetre VPS fixes are agreeing.
    func sawCompass(
        lat: Double,
        lon: Double,
        yaw: Double,
        sdPos: Double = 4.5,
        sdYawDeg: Double = 6.0,
        varE: Double? = nil,
        covEN: Double = 0.0,
        varN: Double? = nil,
        at v: Vio
    ) {
        guard lat.isFinite, lon.isFinite, yaw.isFinite, sdPos.isFinite, sdYawDeg.isFinite else { return }
        if origin == nil { origin = Frame0(lat: lat, lon: lon) }
        let clampedPos = max(2.5, min(12.0, sdPos))
        let clampedYawRad = max(0.05, min(0.35, sdYawDeg * .pi / 180.0))
        let minVar = clampedPos * clampedPos
        var sVE: Double? = nil, sVN: Double? = nil, sCEN = 0.0
        if let ve = varE, let vn = varN, ve.isFinite, vn.isFinite, covEN.isFinite {
            let cve = max(minVar, min(256.0, ve))
            let cvn = max(minVar, min(256.0, vn))
            let maxCov = 0.85 * (cve * cvn).squareRoot()
            sVE = cve
            sVN = cvn
            sCEN = max(-maxCov, min(maxCov, covEN))
        }
        compassFixes.append(Seen(
            v: v, p: origin!.local(lat, lon, 0), yaw: yaw * .pi / 180,
            sd: clampedPos, walked: walked, corners: 0, time: clock, yawSD: clampedYawRad,
            varE: sVE, covEN: sCEN, varN: sVN
        ))
        compassFixes.removeAll { walked - $0.walked > 120 || (clock > 0 && clock - $0.time > 150) }
        if compassFixes.count > 30 { compassFixes.removeFirst() }
        solve()
    }

    /// Consistency cluster for Tier-2 OSM Compass fixes (looser tolerances than centimetre VPS; single fix accepted immediately).
    private func compassGroup() -> [Seen] {
        guard !compassFixes.isEmpty else { return [] }
        if compassFixes.count == 1 { return compassFixes }
        var best: [Seen] = [], most = 0.0
        for h in compassFixes {
            let t = h.v.yaw - h.yaw!, c = cos(t), s = sin(t)
            let a = compassFixes.filter { f in
                let da = f.v.a - h.v.a, db = f.v.b - h.v.b, far = hypot(da, db)
                let off = hypot(h.p.e + c * da - s * db - f.p.e, h.p.n + s * da + c * db - f.p.n)
                let dy = f.v.yaw - f.yaw! - t
                return off < 8.0 + 0.08 * far && abs(atan2(sin(dy), cos(dy))) < 0.35
            }
            let w = a.reduce(0) { $0 + exp(-(walked - $1.walked) / 40) }
            if w > most { most = w; best = a }
        }
        return best.isEmpty ? [compassFixes.last!] : best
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
        fixes.removeAll { walked - $0.walked > 150 || (clock > 0 && clock - $0.time > 180) }
        compassFixes.removeAll { walked - $0.walked > 120 || (clock > 0 && clock - $0.time > 150) }
        let good = group(); agreeing = good.count; lastGood = good.map(\.walked).max()
        let vpsFresh = !good.isEmpty && (walked - (lastGood ?? walked)) < 100
        let activeVPS = vpsFresh ? good : []
        let goodCompass = (activeVPS.isEmpty && !compassFixes.isEmpty) ? compassGroup() : []
        lastCompass = goodCompass.map(\.walked).max()

        var sw = 0.0, a = 0.0, b = 0.0, u = 0.0, e = 0.0, n = 0.0, up = 0.0, suw = 0.0
        func weight(_ s: Seen, _ tier: Int) -> Double {
            let dt = clock > 0 ? max(0, clock - s.time) : 0
            if tier == 2 { return exp(-(walked - s.walked) / 25 - dt / 120) / (s.sd * s.sd) }
            if tier == 1 { return exp(-(walked - s.walked) / 30 - dt / 90) / (s.sd * s.sd) }
            return exp(-(walked - s.walked) / 150 - dt / 240) / (s.sd * s.sd * 25)
        }
        let all = activeVPS.map { ($0, weight($0, 2), 2) }
            + goodCompass.map { ($0, weight($0, 1), 1) }
            + gps.map { ($0, weight($0, 0), 0) }
        for (s, w, tier) in all { sw += w; a += w * s.v.a; b += w * s.v.b; e += w * s.p.e; n += w * s.p.n; if tier == 2 { suw += w; u += w * s.v.up; up += w * s.p.up } }
        guard sw > 0 else { source = lastGPS == nil ? .none : .gps; return }
        a /= sw; b /= sw; e /= sw; n /= sw
        var C = 0.0, S = 0.0, known = 0.0
        for (s, w, _) in all {
            let x = s.v.a - a, y = s.v.b - b, X = s.p.e - e, Y = s.p.n - n; C += w * (x * X + y * Y); S += w * (x * Y - y * X); known += w * (x * x + y * y)
            if let h = s.yaw { let k = exp(-(walked - s.walked) / 25) / (s.yawSD * s.yawSD), t = s.v.yaw - h; C += k * cos(t); S += k * sin(t); known += k }
        }
        guard known > 16, hypot(C, S) > 0 else { turn = nil; source = .gps; return }  // direction known to about 15 degrees or better, else GPS alone is safer
        // Direction gains from a long stretch, position does not (VIO's length can be 1% off): the shift comes from the last few metres of photos.
        let r = hypot(C, S), cRot = C / r, sRot = S / r
        let newest = activeVPS.map(\.walked).max() ?? goodCompass.map(\.walked).max() ?? walked, since = walked - newest
        let useAnisoCompass = activeVPS.isEmpty && goodCompass.contains(where: { $0.varE != nil && $0.varN != nil })
        if useAnisoCompass {
            // Exact 2x2 precision-matrix WLS for Tier-2 Compass translation: preserves sharp lateral accuracy
            // while letting turns/junctions resolve longitudinal ambiguity along straight streets.
            var hee = 0.0, hen = 0.0, hnn = 0.0, re = 0.0, rn = 0.0
            for (s, w, tier) in all {
                let rotE = cRot * s.v.a - sRot * s.v.b
                let rotN = sRot * s.v.a + cRot * s.v.b
                let deObs = s.p.e - rotE
                let dnObs = s.p.n - rotN
                let lee: Double, len: Double, lnn: Double
                if tier == 1 {
                    let ageDecay = exp(-(newest - s.walked) / 18.0)
                    let vioVar = 9e-4 * since * since
                    let ve = (s.varE ?? (s.sd * s.sd)) + vioVar
                    let vn = (s.varN ?? (s.sd * s.sd)) + vioVar
                    let cen = s.varE != nil ? s.covEN : 0.0
                    let det = max(1e-3, ve * vn - cen * cen)
                    lee = ageDecay * vn / det
                    lnn = ageDecay * ve / det
                    len = -ageDecay * cen / det
                } else {
                    lee = w; lnn = w; len = 0.0
                }
                hee += lee; hen += len; hnn += lnn
                re += lee * deObs + len * dnObs
                rn += len * deObs + lnn * dnObs
            }
            let detH = hee * hnn - hen * hen
            if detH > 1e-9 {
                let te = (hnn * re - hen * rn) / detH
                let tn = (-hen * re + hee * rn) / detH
                turn = (cRot, sRot, (0, 0, 0), Local(e: te, n: tn, up: 0))
            } else {
                sw = 0; a = 0; b = 0; e = 0; n = 0
                for (s, w, tier) in all {
                    let k = tier == 1 ? exp(-(newest - s.walked) / 18) / (s.sd * s.sd + 9e-4 * since * since) : w
                    sw += k; a += k * s.v.a; b += k * s.v.b; e += k * s.p.e; n += k * s.p.n
                }
                turn = (cRot, sRot, (a / sw, b / sw, 0), Local(e: e / sw, n: n / sw, up: 0))
            }
        } else {
            // Exact isotropic Tier-1 VPS / fallback path (unchanged bit-for-bit!)
            sw = 0; a = 0; b = 0; e = 0; n = 0
            for (s, w, tier) in all {
                let k: Double
                if tier == 2 { k = exp(-(newest - s.walked) / 6) / (s.sd * s.sd + 9e-4 * since * since) }
                else if tier == 1 { k = exp(-(newest - s.walked) / 18) / (s.sd * s.sd + 9e-4 * since * since) }
                else { k = w }
                sw += k; a += k * s.v.a; b += k * s.v.b; e += k * s.p.e; n += k * s.p.n
            }
            turn = (cRot, sRot, (a / sw, b / sw, 0), Local(e: e / sw, n: n / sw, up: 0))
        }
        if suw > 0 { height = (up - u) / suw }
        if activeVPS.count >= 2, let t = turn {
            var sq = 0.0
            for f in activeVPS {
                let x = f.v.a - t.mean.a, y = f.v.b - t.mean.b
                let de = (t.to.e + t.c * x - t.s * y) - f.p.e, dn = (t.to.n + t.s * x + t.c * y) - f.p.n
                sq += de * de + dn * dn
            }
            let rms = (sq / Double(activeVPS.count)).squareRoot()
            visualRMS = max(activeVPS.count >= 3 ? 0.04 : 0.08, min(1.5, rms))
        } else {
            visualRMS = 0.25
        }
        if !goodCompass.isEmpty {
            compassRMS = goodCompass.map(\.sd).reduce(0, +) / Double(goodCompass.count)
        }
        source = !activeVPS.isEmpty ? .vps : (!goodCompass.isEmpty ? .compass : .vio)
    }

    /// A place on the map in VIO's own axes (yaw is not set), so that it can be drawn where it stands. nil until the direction is known.
    func vio(lat: Double, lon: Double, up: Double) -> Vio? {
        guard let t = turn, let o = origin else { return nil }
        let p = o.local(lat, lon, up), x = p.e - t.to.e, y = p.n - t.to.n
        return Vio(a: t.mean.a + t.c * x + t.s * y, b: t.mean.b - t.s * x + t.c * y, up: up - (height ?? 0), yaw: 0)
    }

    /// Position now. Call it as often as VIO gives a pose.
    func now() -> Answer? {
        let sinceVPS = lastGood.map { walked - $0 } ?? .infinity
        let sinceComp = lastCompass.map { walked - $0 } ?? .infinity
        guard let t = turn, let v = last else { return lastGPS.map { Answer(p: $0.p, yaw: nil, error: $0.sd, source: .gps, sinceFix: sinceVPS) } }
        let x = v.a - t.mean.a, y = v.b - t.mean.b, p = Local(e: t.to.e + t.c * x - t.s * y, n: t.to.n + t.s * x + t.c * y, up: height.map { v.up + $0 } ?? 0)
        if source == .vps && sinceVPS < 100 {
            return Answer(p: p, yaw: v.yaw - atan2(t.s, t.c), error: hypot(visualRMS, 0.025 * sinceVPS), source: .vps, sinceFix: sinceVPS)
        }
        if source == .compass && sinceComp < 80 {
            return Answer(p: p, yaw: v.yaw - atan2(t.s, t.c), error: hypot(compassRMS, 0.035 * sinceComp), source: .compass, sinceFix: sinceComp)
        }
        return Answer(p: p, yaw: v.yaw - atan2(t.s, t.c), error: lastGPS?.sd ?? 10, source: .vio, sinceFix: sinceVPS)
    }
}
