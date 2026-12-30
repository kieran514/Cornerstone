import Foundation

// Pure-Swift Tier-2 OSM Neural BEV Compass engine (zero Apple frameworks -> compiled & unit-tested directly on Linux).
// Mirrors `tools/geo_utils.py` (OSMTileManager) and `tools/autocompass_v2.py` (fft_correlate_3dof_v2 + decode_pose_subpixel)
// 1:1 so on-device iOS fallback matches PyTorch numerically across every edge case.

// MARK: - 1:1 Clean-Room OpenStreetMap Semantic Rasterizer (128x128 @ 0.5 m/px, +-32 m)

struct OSMRaster {
    static let size = 128
    static let ppm = 2.0  // 0.5 m/px -> covers [-32, +32] m East/North
    static let halfM = 32.0

    /// Flattened (3, 128, 128) Int32 array matching CompassOSM.mlpackage `osm_idx` input layout:
    /// channel 0 = area (0..7), channel 1 = way (0..10), channel 2 = node (0..33).
    let indices: [Int32]
    let centerLat: Double
    let centerLon: Double
    let areaPixels: Int
    let wayPixels: Int
    let nodePixels: Int

    /// True when the local OSM crop contains enough buildings/roads/walls to visually localize against
    /// (prevents wild false snaps in empty parks, rural fields, oceans, or unmapped OSM regions).
    var hasEnoughContext: Bool {
        return (areaPixels + wayPixels) >= 24 && (wayPixels >= 8 || areaPixels >= 20)
    }
}

/// What the app asks an OpenStreetMap server for. It depends only on the S2 square the phone is in, never on where in it,
/// so the server learns no more than a map tile download would show.
enum OSMRequest {
    /// Added round the square, so a crop centred anywhere in it, even on its edge, is fully covered.
    static let marginM = OSMRaster.halfM + 8.0

    /// South, west, north, east in degrees. West is greater than east across the date line, as Overpass expects.
    static func box(_ token: String) -> (s: Double, w: Double, n: Double, e: Double)? {
        let c = Square.corners(token)
        guard let first = c.first else { return nil }
        let lats = c.map(\.lat), lons = c.map { first.lon + remainder($0.lon - first.lon, 360) }
        let s = lats.min()! - marginM / 110_500, n = lats.max()! + marginM / 110_500  // the shortest degree of latitude, so never too small
        guard s > -89.5, n < 89.5 else { return nil }
        let dLon = marginM / (111_195 * cos(max(abs(s), abs(n)) * .pi / 180))
        return (s, remainder(lons.min()! - dLon, 360), n, remainder(lons.max()! + dLon, 360))
    }

    static func query(_ token: String) -> String? {
        guard let b = box(token) else { return nil }
        func down(_ x: Double) -> String { String(format: "%.6f", floor(x * 1e6) / 1e6) }
        func up(_ x: Double) -> String { String(format: "%.6f", ceil(x * 1e6) / 1e6) }
        let area = "\(down(b.s)),\(down(b.w)),\(up(b.n)),\(up(b.e))"
        return "[out:json][timeout:6];(node(\(area));way(\(area)););out body;>;out skel qt;"
    }

    /// Whether an answer may be kept. Overpass says 200 and adds a "remark" when it ran out of time or memory, and then things are missing.
    static func usable(_ d: Data) -> Bool {
        guard let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return false }
        return o["elements"] is [Any] && o["remark"] == nil
    }
}

enum OSMRasterizer {
    private static let buildingKeys: Set<String> = ["building", "building:part"]

    private static let areaClass: [String: UInt8] = [
        "building": 1, "parking": 2, "playground": 3, "pitch": 3,
        "grass": 4, "meadow": 4, "flowerbed": 4, "grassland": 4,
        "park": 5, "garden": 5, "dog_park": 5,
        "forest": 6, "wood": 6, "water": 7, "riverbank": 7,
    ]

    private static let wayClass: [String: UInt8] = [
        "fence": 1, "wall": 2, "retaining_wall": 2, "hedge": 3, "kerb": 4,
        "cycleway": 6,
        "pedestrian": 7, "footway": 7, "steps": 7, "path": 7, "corridor": 7,
        "motorway": 8, "trunk": 8, "primary": 8, "secondary": 8, "tertiary": 8,
        "service": 8, "construction": 8, "track": 8, "unclassified": 8, "residential": 8,
        "motorway_link": 8, "trunk_link": 8, "primary_link": 8, "secondary_link": 8, "tertiary_link": 8,
        "busway": 9, "tree_row": 10,
    ]

    private static let nodeClass: [String: UInt8] = [
        "tree": 1, "stone": 2, "block": 2, "crossing": 3, "street_lamp": 4,
        "traffic_signals": 5, "bus_stop": 6, "stop": 7, "motorway_junction": 8,
        "stop_position": 9, "gate": 10, "lift_gate": 10, "swing_gate": 10, "cycle_barrier": 10,
        "bollard": 11, "bank": 12, "post_office": 12, "restaurant": 13, "fast_food": 13,
        "cafe": 14, "bar": 14, "pub": 14, "biergarten": 14, "pharmacy": 15, "fuel": 16,
        "bicycle_parking": 17, "bicycle_rental": 17, "charging_station": 18,
        "parking_entrance": 19, "atm": 20, "toilets": 21, "vending_machine": 22,
        "fountain": 23, "waste_basket": 24, "bench": 25, "post_box": 26,
        "artwork": 27, "recycling": 28, "give_way": 29, "clock": 30,
        "fire_hydrant": 31, "flagpole": 32, "utility_pole": 32, "street_cabinet": 33,
    ]

    /// Rasterize Overpass API JSON bytes around `(centerLat, centerLon)` into a 128x128x3 semantic OSM crop.
    /// Returns `nil` on invalid JSON or invalid coordinates.
    static func rasterize(overpassJSON data: Data, centerLat: Double, centerLon: Double) -> OSMRaster? {
        guard centerLat.isFinite, centerLon.isFinite, abs(centerLat) <= 89.5, abs(centerLon) <= 180.0 else { return nil }
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let elements = root["elements"] as? [[String: Any]] else { return nil }

        let S = OSMRaster.size
        let plane = S * S
        let ppm = OSMRaster.ppm
        let halfM = OSMRaster.halfM

        // Local WGS-84 meters per degree (exact match to Projection / Frame0)
        let latRad = centerLat * .pi / 180.0
        let sinLat = sin(latRad)
        let w = 1.0 - 6.69437999014e-3 * sinLat * sinLat
        let kn = (.pi / 180.0) * 6_378_137.0 * (1.0 - 6.69437999014e-3) / (w * w.squareRoot())
        let ke = (.pi / 180.0) * 6_378_137.0 * cos(latRad) / w.squareRoot()

        @inline(__always)
        func llToPx(_ lat: Double, _ lon: Double) -> (Int, Int) {
            let x = (lon - centerLon) * ke
            let y = (lat - centerLat) * kn
            let u = Int(((x + halfM) * ppm - 0.5).rounded())
            let v = Int(((halfM - y) * ppm - 0.5).rounded())
            return (u, v)
        }

        // Lowest 1-based class ID wins on overlap (exact match to tools/geo_utils.py)
        var areaCh = [UInt8](repeating: 0, count: plane)
        var wayCh = [UInt8](repeating: 0, count: plane)
        var nodeCh = [UInt8](repeating: 0, count: plane)

        @inline(__always)
        func setMin(_ buf: inout [UInt8], _ x: Int, _ y: Int, _ cls: UInt8) {
            guard x >= 0, x < S, y >= 0, y < S else { return }
            let idx = y * S + x
            let cur = buf[idx]
            if cur == 0 || cls < cur { buf[idx] = cls }
        }

        var nodes: [Int64: (Double, Double)] = [:]
        nodes.reserveCapacity(elements.count)

        for el in elements {
            guard (el["type"] as? String) == "node",
                  let idNum = el["id"] as? NSNumber,
                  let latNum = el["lat"] as? NSNumber,
                  let lonNum = el["lon"] as? NSNumber else { continue }
            let la = latNum.doubleValue, lo = lonNum.doubleValue
            guard la.isFinite, lo.isFinite else { continue }
            nodes[idNum.int64Value] = (la, lo)
            if let tags = el["tags"] as? [String: Any] {
                var cls: UInt8 = 0
                for k in ["highway", "natural", "barrier", "amenity"] {
                    if let val = tags[k] as? String, let c = nodeClass[val] { cls = c; break }
                }
                if cls > 0 {
                    let (u, v) = llToPx(la, lo)
                    setMin(&nodeCh, u, v, cls)
                }
            }
        }

        for el in elements {
            guard (el["type"] as? String) == "way",
                  let tags = el["tags"] as? [String: Any],
                  let ndNums = el["nodes"] as? [NSNumber] else { continue }
            var pts: [(Int, Int)] = []
            pts.reserveCapacity(ndNums.count)
            for n in ndNums {
                if let ll = nodes[n.int64Value] {
                    pts.append(llToPx(ll.0, ll.1))
                }
            }
            guard pts.count >= 2 else { continue }
            let isClosed = ndNums.count >= 4 && ndNums.first!.int64Value == ndNums.last!.int64Value

            var isBuilding = false
            for bk in buildingKeys { if tags[bk] != nil { isBuilding = true; break } }
            if isBuilding && isClosed {
                fillPolygon(&areaCh, size: S, pts: pts, cls: 1)
                drawPolyline(&wayCh, size: S, pts: pts, cls: 5)
                continue
            }
            if isClosed {
                for k in ["landuse", "leisure", "natural", "amenity"] {
                    if let val = tags[k] as? String, let c = areaClass[val] {
                        fillPolygon(&areaCh, size: S, pts: pts, cls: c)
                        break
                    }
                }
            }
            if let hw = tags["highway"] as? String, let c = wayClass[hw] {
                drawPolyline(&wayCh, size: S, pts: pts, cls: c)
            } else if let bar = tags["barrier"] as? String, let c = wayClass[bar] {
                drawPolyline(&wayCh, size: S, pts: pts, cls: c)
            } else if let nat = tags["natural"] as? String, let c = wayClass[nat] {
                drawPolyline(&wayCh, size: S, pts: pts, cls: c)
            }
        }

        var indices = [Int32](repeating: 0, count: 3 * plane)
        var aCnt = 0, wCnt = 0, nCnt = 0
        for i in 0..<plane {
            let a = areaCh[i]; if a > 0 { aCnt += 1; indices[i] = Int32(a) }
            let wy = wayCh[i]; if wy > 0 { wCnt += 1; indices[plane + i] = Int32(wy) }
            let nd = nodeCh[i]; if nd > 0 { nCnt += 1; indices[2 * plane + i] = Int32(nd) }
        }
        return OSMRaster(indices: indices, centerLat: centerLat, centerLon: centerLon, areaPixels: aCnt, wayPixels: wCnt, nodePixels: nCnt)
    }

    /// 1-px Bresenham polyline rasterizer clipped safely to [0, size).
    private static func drawPolyline(_ buf: inout [UInt8], size S: Int, pts: [(Int, Int)], cls: UInt8) {
        for i in 0..<(pts.count - 1) {
            var (x0, y0) = pts[i]
            let (x1, y1) = pts[i + 1]
            // Fast bounding-box reject
            if max(x0, x1) < 0 || min(x0, x1) >= S || max(y0, y1) < 0 || min(y0, y1) >= S { continue }
            let dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1
            let dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1
            var err = dx + dy
            var guardSteps = 0
            let maxSteps = max(S * 4, dx - dy + 4)
            while guardSteps < maxSteps {
                guardSteps += 1
                if x0 >= 0 && x0 < S && y0 >= 0 && y0 < S {
                    let idx = y0 * S + x0
                    if buf[idx] == 0 || cls < buf[idx] { buf[idx] = cls }
                }
                if x0 == x1 && y0 == y1 { break }
                let e2 = 2 * err
                if e2 >= dy { err += dy; x0 += sx }
                if e2 <= dx { err += dx; y0 += sy }
            }
        }
    }

    /// Even-odd scanline polygon fill clipped cleanly to [0, size) with lowest-ID-wins priority.
    private static func fillPolygon(_ buf: inout [UInt8], size S: Int, pts: [(Int, Int)], cls: UInt8) {
        guard pts.count >= 3 else { return }
        var minY = S, maxY = -1, minX = S, maxX = -1
        for (x, y) in pts {
            if y < minY { minY = y }; if y > maxY { maxY = y }
            if x < minX { minX = x }; if x > maxX { maxX = x }
        }
        guard maxY >= 0, minY < S, maxX >= 0, minX < S else { return }
        let yStart = max(0, minY), yEnd = min(S - 1, maxY)
        var xs: [Double] = []
        xs.reserveCapacity(16)
        let n = pts.count
        for y in yStart...yEnd {
            xs.removeAll(keepingCapacity: true)
            let fy = Double(y) + 0.5
            for i in 0..<n {
                let (x0, y0) = pts[i]
                let (x1, y1) = pts[(i + 1) % n]
                let fy0 = Double(y0), fy1 = Double(y1)
                if (fy0 <= fy && fy1 > fy) || (fy1 <= fy && fy0 > fy) {
                    let t = (fy - fy0) / (fy1 - fy0)
                    xs.append(Double(x0) + t * Double(x1 - x0))
                }
            }
            if xs.count < 2 { continue }
            xs.sort()
            var k = 0
            while k + 1 < xs.count {
                let xLo = max(0, Int(ceil(xs[k] - 0.5)))
                let xHi = min(S - 1, Int(floor(xs[k + 1] - 0.5)))
                if xLo <= xHi {
                    let row = y * S
                    for x in xLo...xHi {
                        let idx = row + x
                        if buf[idx] == 0 || cls < buf[idx] { buf[idx] = cls }
                    }
                }
                k += 2
            }
        }
    }
}

// MARK: - Radix-2 2D FFT (Exact zero-wrap 128x128 cross-correlation)

private enum FFT2D {
    private static let n = 128
    private static let logN = 7
    private static let bitRev: [Int] = {
        var rev = [Int](repeating: 0, count: n)
        for i in 0..<n {
            var x = i, r = 0
            for _ in 0..<logN { r = (r << 1) | (x & 1); x >>= 1 }
            rev[i] = r
        }
        return rev
    }()
    // Twiddle factors for forward (-2*pi*k/len) and inverse (+2*pi*k/len)
    private static let cosFwd: [Float] = (0..<(n / 2)).map { cos(-2.0 * .pi * Float($0) / Float(n)) }
    private static let sinFwd: [Float] = (0..<(n / 2)).map { sin(-2.0 * .pi * Float($0) / Float(n)) }

    static func fft1D(_ re: inout [Float], _ im: inout [Float], offset: Int, stride: Int, inverse: Bool) {
        let N = n
        for i in 0..<N {
            let j = bitRev[i]
            if i < j {
                let a = offset + i * stride, b = offset + j * stride
                re.swapAt(a, b); im.swapAt(a, b)
            }
        }
        var len = 2
        while len <= N {
            let half = len >> 1
            let step = N / len
            let sign: Float = inverse ? -1.0 : 1.0
            var i = 0
            while i < N {
                for k in 0..<half {
                    let tw = k * step
                    let wr = cosFwd[tw]
                    let wi = sign * sinFwd[tw]
                    let uIdx = offset + (i + k) * stride
                    let vIdx = offset + (i + k + half) * stride
                    let vr = re[vIdx], vi = im[vIdx]
                    let tr = wr * vr - wi * vi
                    let ti = wr * vi + wi * vr
                    let ur = re[uIdx], ui = im[uIdx]
                    re[uIdx] = ur + tr; im[uIdx] = ui + ti
                    re[vIdx] = ur - tr; im[vIdx] = ui - ti
                }
                i += len
            }
            len <<= 1
        }
        if inverse {
            let inv = 1.0 / Float(N)
            for i in 0..<N {
                let idx = offset + i * stride
                re[idx] *= inv; im[idx] *= inv
            }
        }
    }

    static func fft2D(_ re: inout [Float], _ im: inout [Float], inverse: Bool) {
        let N = n
        for y in 0..<N { fft1D(&re, &im, offset: y * N, stride: 1, inverse: inverse) }
        for x in 0..<N { fft1D(&re, &im, offset: x, stride: N, inverse: inverse) }
    }
}

// MARK: - 3-DoF Volume Correlation, 5-Frame ARKit VIO Fusion, and Bayesian Pose Decoding

struct CompassFix {
    let lat: Double
    let lon: Double
    let yawDeg: Double       // clockwise from North, [0, 360)
    let sdPosM: Double       // honest 1-sigma position uncertainty in metres (sharp / minor axis)
    let sdYawDeg: Double     // honest 1-sigma heading uncertainty in degrees
    let confidence: Double   // posterior mass within +-5 m of peak in [0, 1]
    let framesFused: Int     // 1..8 ARKit VIO frames fused
    let shiftFromGPSM: Double
    let varE: Double         // calibrated East variance (m^2), >= sdPosM^2
    let covEN: Double        // calibrated East-North covariance (m^2)
    let varN: Double         // calibrated North variance (m^2), >= sdPosM^2
}

struct CompassVolume {
    static let nRot = 64
    static let gridSize = 64
    static let channels = 24
    static let fftSize = 128

    /// Raw (un-scaled by temp) 3-DoF correlation scores `(64, 64, 64)` at 1.0 m/px around `(centerLat, centerLon)`.
    /// Uncomputed yaw bins (outside search cone) are filled with `-1e9`.
    let scores: [Float]
    let activeBins: [Int]
    let centerLat: Double
    let centerLon: Double
    let temp: Float
}

final class CompassMatcher {
    struct CachedFrame {
        let volume: CompassVolume
        let vioA: Double
        let vioB: Double
        let vioYawRad: Double
        let timestamp: Double
        let sharpness: Float
    }

    private var history: [CachedFrame] = []
    private let maxFrames: Int
    private let maxAgeSec: Double
    private let minStepM: Double
    private let maxEvictDistM: Double

    /// Cached pre-FFT'd map embedding (`24 x 128 x 128` complex) so rotating across yaws & walking frames never re-FFTs the map!
    private var cachedMapKey: (lat: Double, lon: Double)?
    private var cachedMapRe: [[Float]] = []
    private var cachedMapIm: [[Float]] = []

    init(maxFrames: Int = 8, maxAgeSec: Double = 50.0, minStepM: Double = 3.5, maxEvictDistM: Double = 32.0) {
        self.maxFrames = maxFrames
        self.maxAgeSec = maxAgeSec
        self.minStepM = minStepM
        self.maxEvictDistM = maxEvictDistM
    }

    func reset() {
        history.removeAll()
        cachedMapKey = nil
        cachedMapRe.removeAll()
        cachedMapIm.removeAll()
    }

    /// Precompute 2D FFT of `mapFeat` (24, 64, 64) once per map crop.
    func setMapEmbedding(_ mapFeat: [Float], centerLat: Double, centerLon: Double) {
        let C = CompassVolume.channels, H = CompassVolume.gridSize, N = CompassVolume.fftSize
        guard mapFeat.count == C * H * H else { return }
        cachedMapRe = Array(repeating: [Float](repeating: 0, count: N * N), count: C)
        cachedMapIm = Array(repeating: [Float](repeating: 0, count: N * N), count: C)
        for c in 0..<C {
            let srcBase = c * H * H
            for y in 0..<H {
                let dstRow = y * N, srcRow = srcBase + y * H
                for x in 0..<H { cachedMapRe[c][dstRow + x] = mapFeat[srcRow + x] }
            }
            FFT2D.fft2D(&cachedMapRe[c], &cachedMapIm[c], inverse: false)
        }
        cachedMapKey = (centerLat, centerLon)
    }

    /// Correlate `bev` (24, 64, 64) and `valid` (64, 64) against the cached map embedding across yaw bins.
    /// When `compassYawDeg` is provided, searches `+-halfConeDeg` (default +-65 deg = ~23 bins, 2.7x faster and eliminates 180-deg street flips).
    func correlate(
        bev: [Float],
        valid: [Float],
        temp: Float,
        compassYawDeg: Double? = nil,
        halfConeDeg: Double = 65.0
    ) -> CompassVolume? {
        let C = CompassVolume.channels, H = CompassVolume.gridSize, R = CompassVolume.nRot, N = CompassVolume.fftSize
        guard let mk = cachedMapKey, cachedMapRe.count == C, bev.count == C * H * H, valid.count == H * H else { return nil }

        var validSum: Float = 0
        for v in valid where v.isFinite && v > 0 { validSum += v }
        let areaDenom = sqrt(max(16.0, validSum))

        let degPerBin = 360.0 / Double(R)
        var bins: [Int] = []
        if let hdg = compassYawDeg, hdg.isFinite {
            for r in 0..<R {
                let y = Double(r) * degPerBin
                var dy = (y - hdg).truncatingRemainder(dividingBy: 360.0)
                if dy > 180 { dy -= 360 } else if dy < -180 { dy += 360 }
                if abs(dy) <= halfConeDeg { bins.append(r) }
            }
        } else {
            bins = Array(0..<R)
        }

        var scores = [Float](repeating: -1e9, count: R * H * H)
        var bRe = [Float](repeating: 0, count: N * N)
        var bIm = [Float](repeating: 0, count: N * N)
        var accRe = [Float](repeating: 0, count: N * N)
        var accIm = [Float](repeating: 0, count: N * N)

        let halfH = Float(H) * 0.5
        let halfHInt = H / 2

        for r in bins {
            let angle = Float(r) * (2.0 * .pi / Float(R))
            let ca = cos(angle), sa = sin(angle)
            accRe.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            accIm.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }

            for c in 0..<C {
                bRe.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
                bIm.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
                let srcBase = c * H * H
                // Exact equivalent of F.grid_sample(bev, affine_grid(theta), mode="bilinear", align_corners=False)
                // theta = [[ca, sa, 0], [-sa, ca, 0]]
                for y in 0..<H {
                    let ny = (Float(y) + 0.5) / halfH - 1.0
                    let dstRow = y * N
                    for x in 0..<H {
                        let nx = (Float(x) + 0.5) / halfH - 1.0
                        let sxNorm = ca * nx + sa * ny
                        let syNorm = -sa * nx + ca * ny
                        let fx = (sxNorm + 1.0) * halfH - 0.5
                        let fy = (syNorm + 1.0) * halfH - 0.5
                        let x0 = Int(floor(fx)), y0 = Int(floor(fy))
                        let wx = fx - Float(x0), wy = fy - Float(y0)
                        var val: Float = 0
                        if x0 >= 0 && x0 < H && y0 >= 0 && y0 < H { val += (1 - wx) * (1 - wy) * bev[srcBase + y0 * H + x0] }
                        if x0 + 1 >= 0 && x0 + 1 < H && y0 >= 0 && y0 < H { val += wx * (1 - wy) * bev[srcBase + y0 * H + (x0 + 1)] }
                        if x0 >= 0 && x0 < H && y0 + 1 >= 0 && y0 + 1 < H { val += (1 - wx) * wy * bev[srcBase + (y0 + 1) * H + x0] }
                        if x0 + 1 >= 0 && x0 + 1 < H && y0 + 1 >= 0 && y0 + 1 < H { val += wx * wy * bev[srcBase + (y0 + 1) * H + (x0 + 1)] }
                        bRe[dstRow + x] = val
                    }
                }
                FFT2D.fft2D(&bRe, &bIm, inverse: false)
                let mRe = cachedMapRe[c], mIm = cachedMapIm[c]
                for i in 0..<(N * N) {
                    // F_map * conj(F_bev)
                    let mr = mRe[i], mi = mIm[i], br = bRe[i], bi = bIm[i]
                    accRe[i] += mr * br + mi * bi
                    accIm[i] += mi * br - mr * bi
                }
            }
            FFT2D.fft2D(&accRe, &accIm, inverse: true)
            // Roll by (H/2, H/2) mod N and slice [0..<H, 0..<H]
            let outBase = r * H * H
            for y in 0..<H {
                let sy = (y - halfHInt + N) & (N - 1)
                let srcRow = sy * N
                let dstRow = outBase + y * H
                for x in 0..<H {
                    let sx = (x - halfHInt + N) & (N - 1)
                    scores[dstRow + x] = accRe[srcRow + sx] / areaDenom
                }
            }
        }
        return CompassVolume(scores: scores, activeBins: bins, centerLat: mk.lat, centerLon: mk.lon, temp: temp)
    }

    /// Fast single-pass peak-contrast sharpness weight in [0.55, 2.0]: crisp junction/turn frames get up to 2x weight
    /// while flat repetitive straight-road frames get down-weighted instead of diluting informative keyframes.
    private static func volumeSharpness(_ volume: CompassVolume) -> Float {
        let H = CompassVolume.gridSize
        var count = 0
        var sum: Double = 0
        var sumSq: Double = 0
        var maxV: Float = -Float.greatestFiniteMagnitude
        for r in volume.activeBins {
            let base = r * H * H
            for i in 0..<(H * H) {
                let v = volume.scores[base + i]
                if v.isFinite && v > -1e8 {
                    let dv = Double(v)
                    sum += dv
                    sumSq += dv * dv
                    if v > maxV { maxV = v }
                    count += 1
                }
            }
        }
        guard count >= 64, maxV.isFinite else { return 1.0 }
        let mean = sum / Double(count)
        let variance = max(0.0, sumSq / Double(count) - mean * mean)
        let std = max(1e-3, variance.squareRoot())
        let z = (Double(maxV) - mean) / std
        return Float(max(0.55, min(2.0, (z - 2.0) / 2.5)))
    }

    /// Add the latest correlated volume + ARKit VIO pose, fuse up to `maxFrames` recent VIO-separated volumes
    /// with peak-sharpness weighting, apply calibrated Bayesian GPS + magnetometer priors, and decode an
    /// anisotropic confidence-gated pose fix.
    func updateAndDecode(
        volume: CompassVolume,
        vioA: Double,
        vioB: Double,
        vioYawRad: Double,
        timestamp: Double,
        gpsLat: Double,
        gpsLon: Double,
        gpsAccuracyM: Double,
        compassYawDeg: Double?
    ) -> CompassFix? {
        // Evict stale or distant (> maxEvictDistM from current map center) cached volumes
        let f0 = Frame0(lat: volume.centerLat, lon: volume.centerLon)
        history.removeAll { item in
            let dt = timestamp > 0 ? abs(timestamp - item.timestamp) : 0
            let loc = f0.local(item.volume.centerLat, item.volume.centerLon, 0)
            return dt > maxAgeSec || hypot(loc.e, loc.n) > maxEvictDistM
        }

        let sharp = Self.volumeSharpness(volume)
        let cur = CachedFrame(volume: volume, vioA: vioA, vioB: vioB, vioYawRad: vioYawRad, timestamp: timestamp, sharpness: sharp)

        // Keep spatially distinct keyframes (>= minStepM or >= 18 deg turn) in the wider VIO rig
        if let last = history.last {
            let moved = hypot(vioA - last.vioA, vioB - last.vioB)
            let dy = abs(atan2(sin(vioYawRad - last.vioYawRad), cos(vioYawRad - last.vioYawRad))) * 180.0 / .pi
            if moved >= minStepM || dy >= 18.0 {
                history.append(cur)
                if history.count > maxFrames { history.removeFirst() }
            }
        } else {
            history.append(cur)
        }

        // Fuse current frame (anchor) with all other keyframes in `history`
        var framesToFuse: [CachedFrame] = history
        if let last = framesToFuse.last, hypot(vioA - last.vioA, vioB - last.vioB) > 0.1 {
            framesToFuse.append(cur)
            if framesToFuse.count > maxFrames { framesToFuse.removeFirst() }
        }

        let fused = fuseVolumes(anchor: cur, others: framesToFuse.filter {
            hypot($0.vioA - cur.vioA, $0.vioB - cur.vioB) > 0.5 || abs($0.timestamp - cur.timestamp) > 0.2
        })
        let nFused = fused.count

        // Calibrated multi-frame effective temperature scaling smoothly with sqrt(nFused) (1-fr ~14, 5-fr ~32, 8-fr ~32)
        let effTemp = max(6.0, min(32.0, volume.temp * 0.38 * sqrt(Float(nFused))))
        let gpsSigma = max(8.0, min(18.0, gpsAccuracyM))
        let gpsLocal = f0.local(gpsLat, gpsLon, 0)

        return Self.decodeBayesian(
            scores: fused.scores,
            activeBins: volume.activeBins,
            temp: effTemp,
            centerLat: volume.centerLat,
            centerLon: volume.centerLon,
            gpsEastM: gpsLocal.e,
            gpsNorthM: gpsLocal.n,
            gpsSigmaM: gpsSigma,
            compassYawDeg: compassYawDeg,
            compassSigmaDeg: 35.0,
            framesFused: nFused
        )
    }

    /// Rigidly warp historical volumes into the anchor frame's coordinate frame using ARKit VIO relative motion
    /// with per-voxel sharpness-weighted averaging across in-bounds samples.
    /// In `Vio`: `a, b` are level VIO meters, `yaw` is CW from `+b` in radians.
    /// So forward unit vector in VIO = `(sin(yaw), cos(yaw))`, right unit vector = `(cos(yaw), -sin(yaw))`.
    private func fuseVolumes(anchor: CachedFrame, others: [CachedFrame]) -> (scores: [Float], count: Int) {
        let R = CompassVolume.nRot, H = CompassVolume.gridSize
        if others.isEmpty { return (anchor.volume.scores, 1) }

        var out = [Float](repeating: -1e9, count: R * H * H)
        var wSum = [Float](repeating: 0, count: R * H * H)
        let w0 = anchor.sharpness
        for r in anchor.volume.activeBins {
            let base = r * H * H
            for i in 0..<(H * H) {
                let s0 = anchor.volume.scores[base + i]
                if s0.isFinite && s0 > -1e8 {
                    out[base + i] = w0 * s0
                    wSum[base + i] = w0
                }
            }
        }

        let anchorFrame = Frame0(lat: anchor.volume.centerLat, lon: anchor.volume.centerLon)
        let ca0 = cos(anchor.vioYawRad), sa0 = sin(anchor.vioYawRad)
        let degPerBin = 360.0 / Double(R)
        var used = 1

        for other in others {
            let da = other.vioA - anchor.vioA
            let db = other.vioB - anchor.vioB
            let dFwd = da * sa0 + db * ca0
            let dRight = da * ca0 - db * sa0
            let dYawDeg = atan2(sin(other.vioYawRad - anchor.vioYawRad), cos(other.vioYawRad - anchor.vioYawRad)) * 180.0 / .pi
            let rShift = Int((dYawDeg / degPerBin).rounded())

            // Offset between other's map center and anchor's map center in meters
            let mapOff = anchorFrame.local(other.volume.centerLat, other.volume.centerLon, 0)
            let oScores = other.volume.scores
            let wt = other.sharpness
            used += 1

            for r in anchor.volume.activeBins {
                let rOther = ((r + rShift) % R + R) % R
                let psi = Double(r) * (2.0 * .pi / Double(R))
                let cp = cos(psi), sp = sin(psi)
                // World displacement from anchor to other (East, North), shifted into other's map crop
                let dE = dRight * cp + dFwd * sp - mapOff.e
                let dN = -dRight * sp + dFwd * cp - mapOff.n

                let dstBase = r * H * H
                let srcBase = rOther * H * H
                for y in 0..<H {
                    let fy = Double(y) - dN
                    if fy < 0.0 || fy > Double(H - 1) { continue }
                    let y0 = Int(floor(fy))
                    let y1 = min(H - 1, y0 + 1)
                    let wy = Float(fy - Double(y0))
                    for x in 0..<H {
                        let fx = Double(x) + dE
                        if fx < 0.0 || fx > Double(H - 1) { continue }
                        let x0 = Int(floor(fx))
                        let x1 = min(H - 1, x0 + 1)
                        let wx = Float(fx - Double(x0))
                        let v00 = oScores[srcBase + y0 * H + x0]
                        let v10 = oScores[srcBase + y0 * H + x1]
                        let v01 = oScores[srcBase + y1 * H + x0]
                        let v11 = oScores[srcBase + y1 * H + x1]
                        if v00 > -1e8 && v10 > -1e8 && v01 > -1e8 && v11 > -1e8 {
                            let s = (1 - wx) * (1 - wy) * v00 + wx * (1 - wy) * v10 + (1 - wx) * wy * v01 + wx * wy * v11
                            let idx = dstBase + y * H + x
                            if wSum[idx] > 0 {
                                out[idx] += wt * s
                                wSum[idx] += wt
                            } else {
                                out[idx] = wt * s
                                wSum[idx] = wt
                            }
                        }
                    }
                }
            }
        }
        for r in anchor.volume.activeBins {
            let base = r * H * H
            for i in 0..<(H * H) {
                let w = wSum[base + i]
                if w > 0 { out[base + i] /= w } else { out[base + i] = -1e9 }
            }
        }
        return (out, used)
    }

    static func decodeBayesian(
        scores: [Float],
        activeBins: [Int],
        temp: Float,
        centerLat: Double,
        centerLon: Double,
        gpsEastM: Double,
        gpsNorthM: Double,
        gpsSigmaM: Double,
        compassYawDeg: Double?,
        compassSigmaDeg: Double = 35.0,
        framesFused: Int = 1,
        minConfidence: Double = 0.22
    ) -> CompassFix? {
        let R = CompassVolume.nRot, H = CompassVolume.gridSize
        guard !activeBins.isEmpty, scores.count == R * H * H else { return nil }

        let degPerBin = 360.0 / Double(R)
        let inv2SigXY = -0.5 / (gpsSigmaM * gpsSigmaM)
        let inv2SigYaw = -0.5 / (compassSigmaDeg * compassSigmaDeg)

        var lp = [Float](repeating: -1e9, count: R * H * H)
        var maxLP: Float = -Float.greatestFiniteMagnitude
        var bestR = activeBins[0], bestY = H / 2, bestX = H / 2

        for r in activeBins {
            var yawPrior: Double = 0
            if let hdg = compassYawDeg, hdg.isFinite {
                var dy = (Double(r) * degPerBin - hdg).truncatingRemainder(dividingBy: 360.0)
                if dy > 180 { dy -= 360 } else if dy < -180 { dy += 360 }
                yawPrior = dy * dy * inv2SigYaw
            }
            let base = r * H * H
            for y in 0..<H {
                let northM = 31.5 - Double(y)
                let dn = northM - gpsNorthM
                for x in 0..<H {
                    let s = scores[base + y * H + x]
                    guard s.isFinite, s > -1e8 else { continue }
                    let eastM = Double(x) - 31.5
                    let de = eastM - gpsEastM
                    let val = s * temp + Float((de * de + dn * dn) * inv2SigXY + yawPrior)
                    lp[base + y * H + x] = val
                    if val > maxLP { maxLP = val; bestR = r; bestY = y; bestX = x }
                }
            }
        }
        guard maxLP.isFinite, maxLP > -1e8 else { return nil }

        // Posterior probability mass within +-5 m of peak (confidence gate!)
        var sumExp: Double = 0
        var nearExp: Double = 0
        for r in activeBins {
            let base = r * H * H
            for y in 0..<H {
                let inY = abs(y - bestY) <= 5
                for x in 0..<H {
                    let v = lp[base + y * H + x]
                    if v < maxLP - 30 { continue }
                    let e = exp(Double(v - maxLP))
                    sumExp += e
                    if inY && abs(x - bestX) <= 5 { nearExp += e }
                }
            }
        }
        guard sumExp > 0 else { return nil }
        let conf5m = nearExp / sumExp
        guard conf5m >= minConfidence else { return nil }

        // 3x3x3 soft-argmax sub-pixel / sub-bin refinement around (bestR, bestY, bestX)
        var patchVals = [Double](repeating: -1e9, count: 27)
        var pMax = -Double.greatestFiniteMagnitude
        var pi = 0
        for dr in -1...1 {
            let rr = ((bestR + dr) % R + R) % R
            for dy in -1...1 {
                let yy = max(0, min(H - 1, bestY + dy))
                for dx in -1...1 {
                    let xx = max(0, min(H - 1, bestX + dx))
                    let v = Double(lp[rr * H * H + yy * H + xx])
                    patchVals[pi] = v
                    if v > pMax { pMax = v }
                    pi += 1
                }
            }
        }
        var wSum = 0.0, offR = 0.0, offY = 0.0, offX = 0.0
        pi = 0
        for dr in -1...1 {
            for dy in -1...1 {
                for dx in -1...1 {
                    let w = exp(patchVals[pi] - pMax)
                    wSum += w
                    offR += w * Double(dr)
                    offY += w * Double(dy)
                    offX += w * Double(dx)
                    pi += 1
                }
            }
        }
        if wSum > 0 { offR /= wSum; offY /= wSum; offX /= wSum }

        let estEast = (Double(bestX) + offX) - 31.5
        let estNorth = 31.5 - (Double(bestY) + offY)
        var estYaw = ((Double(bestR) + offR) * degPerBin).truncatingRemainder(dividingBy: 360.0)
        if estYaw < 0 { estYaw += 360.0 }

        let shiftM = hypot(estEast - gpsEastM, estNorth - gpsNorthM)
        // Safety clamp: reject implausible jumps far outside GPS uncertainty
        guard shiftM <= max(24.0, 2.5 * gpsSigmaM) else { return nil }

        let f0 = Frame0(lat: centerLat, lon: centerLon)
        let wCoord = f0.world(Local(e: estEast, n: estNorth, up: 0))
        guard wCoord.lat.isFinite, wCoord.lon.isFinite else { return nil }

        // Honest uncertainty scaling with confidence and number of fused frames
        let basePosSD = framesFused >= 3 ? 3.5 : (framesFused == 2 ? 4.5 : 5.5)
        let sdPosM = max(2.5, min(8.0, basePosSD / max(0.45, conf5m)))
        let sdYawDeg = framesFused >= 3 ? 4.5 : (framesFused == 2 ? 5.5 : 7.0)

        // Calibrated 2x2 anisotropic spatial covariance in +-14 m window around peak:
        // preserves exact calibrated `sdPosM` on the sharp (lateral) axis and ONLY inflates
        // the ambiguous longitudinal ridge up to 2.0x (never overconfident at night!).
        let ly0 = max(0, bestY - 14), ly1 = min(H - 1, bestY + 14)
        let lx0 = max(0, bestX - 14), lx1 = min(H - 1, bestX + 14)
        let subH = ly1 - ly0 + 1, subW = lx1 - lx0 + 1
        var wXY = [Double](repeating: 0.0, count: subH * subW)
        var swXY = 0.0
        for r in activeBins {
            let base = r * H * H
            for y in ly0...ly1 {
                let rowOff = (y - ly0) * subW
                for x in lx0...lx1 {
                    let v = lp[base + y * H + x]
                    if v < maxLP - 30 { continue }
                    let w = exp(0.5 * Double(v - maxLP))
                    wXY[rowOff + (x - lx0)] += w
                    swXY += w
                }
            }
        }

        var varE = sdPosM * sdPosM
        var varN = sdPosM * sdPosM
        var covEN = 0.0
        if swXY > 1e-9 {
            var cEE = 0.0, cNN = 0.0, cEN = 0.0
            for y in ly0...ly1 {
                let dn = (31.5 - Double(y)) - estNorth
                let rowOff = (y - ly0) * subW
                for x in lx0...lx1 {
                    let w = wXY[rowOff + (x - lx0)]
                    if w <= 0 { continue }
                    let de = (Double(x) - 31.5) - estEast
                    cEE += w * de * de
                    cNN += w * dn * dn
                    cEN += w * de * dn
                }
            }
            cEE = cEE / swXY + 1.0
            cNN = cNN / swXY + 1.0
            cEN = cEN / swXY
            let tr = cEE + cNN
            let diff = cEE - cNN
            let disc = hypot(diff, 2.0 * cEN)
            let lamMax = max(0.5, 0.5 * (tr + disc))
            let lamMin = max(0.5, 0.5 * (tr - disc))
            let ratio = min(2.0, max(1.0, (lamMax / lamMin).squareRoot()))
            let theta = 0.5 * atan2(2.0 * cEN, diff)
            let ux = cos(theta), uy = sin(theta)
            let vMin = sdPosM * sdPosM
            let vMax = (sdPosM * ratio) * (sdPosM * ratio)
            varE = vMax * ux * ux + vMin * uy * uy
            varN = vMax * uy * uy + vMin * ux * ux
            covEN = (vMax - vMin) * ux * uy
        }

        return CompassFix(
            lat: wCoord.lat, lon: wCoord.lon, yawDeg: estYaw,
            sdPosM: sdPosM, sdYawDeg: sdYawDeg,
            confidence: conf5m, framesFused: framesFused, shiftFromGPSM: shiftM,
            varE: varE, covEN: covEN, varN: varN
        )
    }
}
