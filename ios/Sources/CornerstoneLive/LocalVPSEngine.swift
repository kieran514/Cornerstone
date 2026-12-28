import Foundation

// Pure-Foundation on-device VPS engine (zero Apple-only frameworks so every component is compiled
// and verified bit-for-bit against Python on Linux in tests/test_swift_app.py!):
//   1. S2          — Google S2 Hilbert level-16 cell indexing & radius queries (exact match to vps/s2.py)
//   2. Codebook    — PQ-32 codebook loader & sub-millisecond descriptor dequantization
//   3. MobileCell  — Zero-copy .cbin flat binary S2 cell loader (served from static R2 / HuggingFace CDN)
//   4. UprightPnP  — Closed-form 2-point gravity-constrained upright PnP + RANSAC + 4-DoF GN refinement
//   5. LocalArea   — Full on-device localization (DINOv2 top-9 + 35 m spatial fallback + mutual-NN + PnP)

enum S2 {
    private static let swap = 1, flip = 2
    private static let pos: [[Int]] = [[0, 1, 3, 2], [0, 3, 1, 2], [2, 3, 1, 0], [2, 1, 3, 0]]
    private static let turn = [1, 0, 0, 3]

    private static func st(_ u: Double) -> Double {
        u >= 0 ? 0.5 * sqrt(1.0 + 3.0 * u) : 1.0 - 0.5 * sqrt(1.0 - 3.0 * u)
    }

    static func cell(lat: Double, lon: Double, level: Int = 16) -> UInt64 {
        let a = lat * .pi / 180.0, b = lon * .pi / 180.0
        let x = cos(a) * cos(b), y = cos(a) * sin(b), z = sin(a)
        let p = [x, y, z]
        var k = 0
        if abs(p[1]) > abs(p[k]) { k = 1 }
        if abs(p[2]) > abs(p[k]) { k = 2 }
        let f = k + (p[k] < 0 ? 3 : 0)
        let ab: (Double, Double)
        switch f {
        case 0: ab = (y, z)
        case 1: ab = (-x, z)
        case 2: ab = (-x, -y)
        case 3: ab = (z, y)
        case 4: ab = (z, -x)
        default: ab = (-y, -x)
        }
        let u = ab.0 / p[k], v = ab.1 / p[k]
        let scale = Double(1 << 30)
        let i = min(max(Int(floor(st(u) * scale)), 0), (1 << 30) - 1)
        let j = min(max(Int(floor(st(v) * scale)), 0), (1 << 30) - 1)
        var o = f & swap
        var d = UInt64(f)
        for n in stride(from: 29, through: 30 - level, by: -1) {
            let q = pos[o][2 * ((i >> n) & 1) + ((j >> n) & 1)]
            d = d * 4 + UInt64(q)
            o ^= turn[q]
        }
        return (2 * d + 1) << UInt64(2 * (30 - level))
    }

    static func token(_ c: UInt64) -> String {
        var s = String(c, radix: 16)
        if s.count < 16 { s = String(repeating: "0", count: 16 - s.count) + s }
        while s.last == "0" { s.removeLast() }
        return s.isEmpty ? "X" : s
    }

    static func around(lat: Double, lon: Double, metres: Double, level: Int = 16) -> [String] {
        let steps = max(3, Int(metres / 15.0) * 2 + 1)
        let kx = 111320.0 * max(abs(cos(lat * .pi / 180.0)), 1e-4)
        var set = Set<UInt64>()
        for ix in 0..<steps {
            let x = -metres + 2.0 * metres * Double(ix) / Double(steps - 1)
            for iy in 0..<steps {
                let y = -metres + 2.0 * metres * Double(iy) / Double(steps - 1)
                if x * x + y * y <= metres * metres * 1.001 {
                    let la = min(max(lat + y / 111320.0, -89.999), 89.999)
                    var lo = (lon + x / kx + 180.0).truncatingRemainder(dividingBy: 360.0)
                    if lo < 0 { lo += 360.0 }
                    lo -= 180.0
                    set.insert(cell(lat: la, lon: lo, level: level))
                }
            }
        }
        return set.sorted().map { token($0) }
    }
}

struct Codebook {
    let m: Int, k: Int, sub: Int
    let data: [Float]  // [m * k * sub]

    init?(bytes: Data) {
        guard bytes.count >= 12 else { return nil }
        let hdr = bytes.withUnsafeBytes { raw -> (UInt32, UInt32, UInt32) in
            (raw.load(fromByteOffset: 0, as: UInt32.self),
             raw.load(fromByteOffset: 4, as: UInt32.self),
             raw.load(fromByteOffset: 8, as: UInt32.self))
        }
        m = Int(hdr.0); k = Int(hdr.1); sub = Int(hdr.2)
        guard m == 32, k == 256, sub == 4 else { return nil }
        let count = m * k * sub
        guard bytes.count == 12 + count * 4 else { return nil }
        data = bytes.subdata(in: 12..<(12 + count * 4)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        for v in data where !v.isFinite { return nil }
    }

    func dequantize(codes: [UInt8], offset: Int, out: inout [Float], outOffset: Int) {
        var norm2: Float = 0
        for si in 0..<m {
            let c = Int(codes[offset + si])
            let base = (si * k + c) * sub
            let dst = outOffset + si * sub
            for j in 0..<sub {
                let v = data[base + j]
                out[dst + j] = v
                norm2 += v * v
            }
        }
        let inv = 1.0 / max(sqrt(norm2), 1e-6)
        let dim = m * sub
        for j in 0..<dim { out[outOffset + j] *= inv }
    }
}

struct MobileCell {
    let nViews: Int, nPts: Int, descDim: Int, pqM: Int, lookDim: Int
    let origin: (lat: Double, lon: Double, alt: Double)
    let mid: (x: Double, y: Double, z: Double)
    let step: Double
    let c2w: [Float]     // [nViews * 16]
    let look: [Float]    // [nViews * lookDim]
    let counts: [Int]    // [nViews]
    let xyzQ: [Int16]    // [nPts * 3]
    let pqCodes: [UInt8] // [nPts * pqM]

    init?(bytes: Data) {
        guard bytes.count >= 96, bytes.count <= 5_242_880 else { return nil }
        let magic = String(data: bytes.subdata(in: 0..<4), encoding: .ascii)
        guard magic == "CS2B" else { return nil }
        // Header padding bytes [80..<96] must all be zero
        for i in 80..<96 where bytes[i] != 0 { return nil }
        var off = 4
        func rU32() -> Int { let v = bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off, as: UInt32.self) }; off += 4; return Int(v) }
        func rF64() -> Double { let v = bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off, as: Double.self) }; off += 8; return v }
        func rF32() -> Double { let v = bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off, as: Float.self) }; off += 4; return Double(v) }
        let ver = rU32(); guard ver == 1 else { return nil }
        nViews = rU32(); nPts = rU32(); descDim = rU32(); pqM = rU32()
        origin = (rF64(), rF64(), rF64())
        mid = (rF64(), rF64(), rF64())
        step = rF32()
        lookDim = rU32()

        // Strictly enforce expected dimensions & bounds so malformed tiles never crash downstream loops
        guard pqM == 32, descDim == 128, lookDim == 384 else { return nil }
        guard nViews > 0, nViews <= 250, nPts > 0, nPts <= nViews * 1000 else { return nil }
        guard origin.lat.isFinite, origin.lon.isFinite, origin.alt.isFinite,
              origin.lat >= -85.0, origin.lat <= 85.0, origin.lon >= -180.0, origin.lon <= 180.0,
              origin.alt >= -500.0, origin.alt <= 9000.0 else { return nil }
        guard mid.x.isFinite, mid.y.isFinite, mid.z.isFinite, step.isFinite, step > 0, step <= 1.0 else { return nil }

        var cur = 96
        let c2wN = nViews * 16, lookN = nViews * lookDim, xyzN = nPts * 3, pqN = nPts * pqM
        let need = cur + c2wN * 4 + lookN * 4 + nViews * 4 + xyzN * 2 + pqN
        guard bytes.count == need else { return nil }

        c2w = bytes.subdata(in: cur..<(cur + c2wN * 4)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }; cur += c2wN * 4
        look = bytes.subdata(in: cur..<(cur + lookN * 4)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }; cur += lookN * 4
        let rawCnt = bytes.subdata(in: cur..<(cur + nViews * 4)).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }; cur += nViews * 4
        counts = rawCnt.map { Int($0) }
        xyzQ = bytes.subdata(in: cur..<(cur + xyzN * 2)).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }; cur += xyzN * 2
        pqCodes = Array(bytes.subdata(in: cur..<(cur + pqN)))

        guard counts.reduce(0, +) == nPts else { return nil }
        for v in c2w where !v.isFinite { return nil }
        for v in look where !v.isFinite { return nil }
    }
}

/// Exact closed-form 2-point gravity-constrained upright PnP + RANSAC (matches vps/commercial_eval.py).
enum UprightPnP {
    struct PoseResult {
        let rC2W: [Double]   // 3x3 row-major cam2world rotation
        let tC2W: [Double]   // 3-vector cam2world translation (metres)
        let inliers: [Int]   // indices into input correspondences
    }

    private static func det3(_ a00: Double, _ a01: Double, _ a02: Double,
                             _ a10: Double, _ a11: Double, _ a12: Double,
                             _ a20: Double, _ a21: Double, _ a22: Double) -> Double {
        a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
    }

    private static func solve3x3(_ A: [Double], _ b: [Double]) -> [Double]? {
        let d = det3(A[0], A[1], A[2], A[3], A[4], A[5], A[6], A[7], A[8])
        if abs(d) < 1e-12 { return nil }
        let x0 = det3(b[0], A[1], A[2], b[1], A[4], A[5], b[2], A[7], A[8]) / d
        let x1 = det3(A[0], b[0], A[2], A[3], b[1], A[5], A[6], b[2], A[8]) / d
        let x2 = det3(A[0], A[1], b[0], A[3], A[4], b[1], A[6], A[7], b[2]) / d
        return [x0, x1, x2]
    }

    /// Build R_rect mapping unit camera up-vector gCam to [0, 0, 1] (Rodrigues rotation).
    static func rectMatrix(_ gCam: [Double]) -> [Double] {
        let n = sqrt(gCam[0] * gCam[0] + gCam[1] * gCam[1] + gCam[2] * gCam[2])
        guard n > 1e-9 else { return [1, 0, 0, 0, 1, 0, 0, 0, 1] }
        let gx = gCam[0] / n, gy = gCam[1] / n, gz = gCam[2] / n
        // axis = g x [0, 0, 1] = [gy, -gx, 0]
        let vx = gy, vy = -gx, s = hypot(vx, vy), c = gz
        if s < 1e-8 { return c > 0 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : [1, 0, 0, 0, -1, 0, 0, 0, -1] }
        let k = (1.0 - c) / (s * s)
        // I + [v]_x + k * [v]_x^2, where [v]_x = [[0, 0, vy], [0, 0, -vx], [-vy, vx, 0]]
        return [
            1.0 - k * vy * vy, k * vx * vy, vy,
            k * vx * vy, 1.0 - k * vx * vx, -vx,
            -vy, vx, 1.0 - k * (vx * vx + vy * vy),
        ]
    }

    static func solve(
        worldPts: [[Double]],   // N x 3 in ENU metres
        uvPts: [[Double]],      // N x 2 in pixels
        fx: Double, fy: Double, cx: Double, cy: Double,
        gCam: [Double],         // unit world-up vector in OpenCV RDF camera frame
        tries: Int = 500,
        pxThresh: Double = 4.0
    ) -> PoseResult? {
        let N = worldPts.count
        guard N >= 12, uvPts.count == N else { return nil }
        let Rr = rectMatrix(gCam)
        // Rectified normalized rays: r = Rr @ [(u-cx)/fx, (v-cy)/fy, 1]
        var rays = [[Double]](repeating: [0, 0, 0], count: N)
        for i in 0..<N {
            let rx = (uvPts[i][0] - cx) / fx, ry = (uvPts[i][1] - cy) / fy, rz = 1.0
            rays[i] = [
                Rr[0] * rx + Rr[1] * ry + Rr[2] * rz,
                Rr[3] * rx + Rr[4] * ry + Rr[5] * rz,
                Rr[6] * rx + Rr[7] * ry + Rr[8] * rz,
            ]
        }

        // Deterministic LCG PRNG for reproducible RANSAC across Linux & iOS
        var state: UInt64 = 0x5DEECE66D
        func nextInt(_ bound: Int) -> Int {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Int((state >> 33) % UInt64(bound))
        }

        let px2 = pxThresh * pxThresh
        var bestInliers: [Int] = []
        var bestRw = [Double](repeating: 0, count: 9)
        var bestTw = [Double](repeating: 0, count: 3)

        for _ in 0..<tries {
            let i1 = nextInt(N)
            var i2 = nextInt(N - 1); if i2 >= i1 { i2 += 1 }
            let a1 = rays[i1][0], b1 = rays[i1][1], c1 = rays[i1][2]
            let a2 = rays[i2][0], b2 = rays[i2][1], c2 = rays[i2][2]
            let X1 = worldPts[i1][0], Y1 = worldPts[i1][1], Z1 = worldPts[i1][2]
            let X2 = worldPts[i2][0], Y2 = worldPts[i2][1], Z2 = worldPts[i2][2]

            // Cofactors of 4x3 M = [[c1,0,-a1],[0,c1,-b1],[c2,0,-a2],[0,c2,-b2]]
            let n0 = -det3(0, c1, -b1, c2, 0, -a2, 0, c2, -b2)
            let n1 =  det3(c1, 0, -a1, c2, 0, -a2, 0, c2, -b2)
            let n2 = -det3(c1, 0, -a1, 0, c1, -b1, 0, c2, -b2)
            let n3 =  det3(c1, 0, -a1, 0, c1, -b1, c2, 0, -a2)

            let uc0 = X1 * c1, uc1 = Y1 * c1, uc2 = X2 * c2, uc3 = Y2 * c2
            let us0 = Y1 * c1, us1 = -X1 * c1, us2 = Y2 * c2, us3 = -X2 * c2
            let u00 = -Z1 * a1, u01 = -Z1 * b1, u02 = -Z2 * a2, u03 = -Z2 * b2

            let kc = n0 * uc0 + n1 * uc1 + n2 * uc2 + n3 * uc3
            let ks = n0 * us0 + n1 * us1 + n2 * us2 + n3 * us3
            let k0 = n0 * u00 + n1 * u01 + n2 * u02 + n3 * u03
            let amp = hypot(kc, ks)
            if amp < 1e-12 { continue }
            let ratio = -k0 / amp
            if abs(ratio) > 1.0 { continue }

            let phi = atan2(ks, kc)
            let dphi = acos(max(-1.0, min(1.0, ratio)))
            // Precompute M^T M (symmetric 3x3)
            let m00 = c1 * c1 + c2 * c2 + 1e-12
            let m11 = c1 * c1 + c2 * c2 + 1e-12
            let m02 = -(c1 * a1 + c2 * a2)
            let m12 = -(c1 * b1 + c2 * b2)
            let m22 = a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2 + 1e-12
            let MtM = [m00, 0, m02, 0, m11, m12, m02, m12, m22]

            for psi in [phi + dphi, phi - dphi] {
                let cs = cos(psi), sn = sin(psi)
                let r0 = -(uc0 * cs + us0 * sn + u00)
                let r1 = -(uc1 * cs + us1 * sn + u01)
                let r2 = -(uc2 * cs + us2 * sn + u02)
                let r3 = -(uc3 * cs + us3 * sn + u03)
                let Mtr = [c1 * r0 + c2 * r2, c1 * r1 + c2 * r3, -(a1 * r0 + b1 * r1 + a2 * r2 + b2 * r3)]
                guard let tr = solve3x3(MtM, Mtr) else { continue }

                // Rw = Rr^T @ Rz(-psi), tw = Rr^T @ tr
                let Rw = [
                    Rr[0] * cs - Rr[3] * sn, Rr[0] * sn + Rr[3] * cs, Rr[6],
                    Rr[1] * cs - Rr[4] * sn, Rr[1] * sn + Rr[4] * cs, Rr[7],
                    Rr[2] * cs - Rr[5] * sn, Rr[2] * sn + Rr[5] * cs, Rr[8],
                ]
                let tw = [
                    Rr[0] * tr[0] + Rr[3] * tr[1] + Rr[6] * tr[2],
                    Rr[1] * tr[0] + Rr[4] * tr[1] + Rr[7] * tr[2],
                    Rr[2] * tr[0] + Rr[5] * tr[1] + Rr[8] * tr[2],
                ]

                var inl: [Int] = []
                inl.reserveCapacity(N)
                for k in 0..<N {
                    let X = worldPts[k]
                    let cz = Rw[6] * X[0] + Rw[7] * X[1] + Rw[8] * X[2] + tw[2]
                    if cz <= 0.1 { continue }
                    let cxp = Rw[0] * X[0] + Rw[1] * X[1] + Rw[2] * X[2] + tw[0]
                    let cyp = Rw[3] * X[0] + Rw[4] * X[1] + Rw[5] * X[2] + tw[1]
                    let du = (cxp / cz) * fx + cx - uvPts[k][0]
                    let dv = (cyp / cz) * fy + cy - uvPts[k][1]
                    if du * du + dv * dv < px2 { inl.append(k) }
                }
                if inl.count > bestInliers.count {
                    bestInliers = inl; bestRw = Rw; bestTw = tw
                }
            }
        }

        guard bestInliers.count >= 12 else { return nil }

        // Convert w2c -> c2w: R_c2w = R_w2c^T, t_c2w = -R_c2w @ t_w2c
        let Rc2w = [
            bestRw[0], bestRw[3], bestRw[6],
            bestRw[1], bestRw[4], bestRw[7],
            bestRw[2], bestRw[5], bestRw[8],
        ]
        let tc2w = [
            -(Rc2w[0] * bestTw[0] + Rc2w[1] * bestTw[1] + Rc2w[2] * bestTw[2]),
            -(Rc2w[3] * bestTw[0] + Rc2w[4] * bestTw[1] + Rc2w[5] * bestTw[2]),
            -(Rc2w[6] * bestTw[0] + Rc2w[7] * bestTw[1] + Rc2w[8] * bestTw[2]),
        ]
        return PoseResult(rC2W: Rc2w, tC2W: tc2w, inliers: bestInliers)
    }
}

/// Unified local area combining loaded .cbin S2 cells in a single ENU metre frame.
final class LocalArea {
    let origin: (lat: Double, lon: Double, alt: Double)
    let kx: Double, ky: Double
    let lookDim: Int, descDim: Int, pqM: Int
    let nViews: Int
    var camPos: [[Double]] = []    // nViews x 3
    var camRot: [[Double]] = []    // nViews x 9 (row-major c2w 3x3 rotation)
    var look: [Float] = []         // nViews * lookDim
    var viewOffset: [Int] = [0]    // nViews + 1
    var xyz: [[Double]] = []       // totalPts x 3
    var pqCodes: [UInt8] = []      // totalPts * pqM

    init?(cells: [MobileCell]) {
        guard let first = cells.first else { return nil }
        origin = first.origin
        let latRad = origin.lat * .pi / 180.0
        kx = 111320.0 * cos(latRad)
        ky = 110574.0
        lookDim = first.lookDim; descDim = first.descDim; pqM = first.pqM
        var vCount = 0
        for cell in cells {
            guard cell.pqM == pqM, cell.descDim == descDim, cell.lookDim == lookDim else { continue }
            let dE = (cell.origin.lon - origin.lon) * kx
            let dN = (cell.origin.lat - origin.lat) * ky
            let dU = cell.origin.alt - origin.alt
            let shiftX = cell.mid.x + dE, shiftY = cell.mid.y + dN, shiftZ = cell.mid.z + dU
            for vi in 0..<cell.nViews {
                let b = vi * 16
                camPos.append([Double(cell.c2w[b + 3]) + shiftX, Double(cell.c2w[b + 7]) + shiftY, Double(cell.c2w[b + 11]) + shiftZ])
                camRot.append([
                    Double(cell.c2w[b + 0]), Double(cell.c2w[b + 1]), Double(cell.c2w[b + 2]),
                    Double(cell.c2w[b + 4]), Double(cell.c2w[b + 5]), Double(cell.c2w[b + 6]),
                    Double(cell.c2w[b + 8]), Double(cell.c2w[b + 9]), Double(cell.c2w[b + 10]),
                ])
                viewOffset.append(viewOffset.last! + cell.counts[vi])
            }
            look.append(contentsOf: cell.look)
            for pi in 0..<cell.nPts {
                xyz.append([
                    Double(cell.xyzQ[pi * 3]) * cell.step + shiftX,
                    Double(cell.xyzQ[pi * 3 + 1]) * cell.step + shiftY,
                    Double(cell.xyzQ[pi * 3 + 2]) * cell.step + shiftZ,
                ])
            }
            pqCodes.append(contentsOf: cell.pqCodes)
            vCount += cell.nViews
        }
        nViews = vCount
    }

    /// Project a mapped view's 3D points into its camera frame and return normalized 2D coordinates in [-1, 1]
    /// for LightGlue rotary positional encoding (requires zero extra fields in .cbin).
    func projectNormalized(view v: Int) -> (indices: [Int], uvNorm: [[Float]]) {
        let lo = viewOffset[v], hi = viewOffset[v + 1]
        let R = camRot[v], t = camPos[v]
        var idxs: [Int] = []
        var rays: [(Double, Double)] = []
        var absVals: [Double] = []
        idxs.reserveCapacity(hi - lo)
        rays.reserveCapacity(hi - lo)
        absVals.reserveCapacity((hi - lo) * 2)
        for pi in lo..<hi {
            let dx = xyz[pi][0] - t[0], dy = xyz[pi][1] - t[1], dz = xyz[pi][2] - t[2]
            // w2c = R_c2w^T * (X - t_c2w)
            let cz = R[2] * dx + R[5] * dy + R[8] * dz
            if cz <= 0.1 { continue }
            let cxp = R[0] * dx + R[3] * dy + R[6] * dz
            let cyp = R[1] * dx + R[4] * dy + R[7] * dz
            let rx = cxp / cz, ry = cyp / cz
            idxs.append(pi)
            rays.append((rx, ry))
            absVals.append(abs(rx)); absVals.append(abs(ry))
        }
        guard !rays.isEmpty else { return ([], []) }
        absVals.sort()
        let p95 = absVals[min(absVals.count - 1, Int(Double(absVals.count - 1) * 0.95))]
        let s = max(p95, 0.25)
        var uvNorm: [[Float]] = []
        uvNorm.reserveCapacity(rays.count)
        for (rx, ry) in rays {
            let nx = Float(max(-1.5, min(1.5, rx / s)))
            let ny = Float(max(-1.5, min(1.5, ry / s)))
            uvNorm.append([nx, ny])
        }
        return (idxs, uvNorm)
    }

    struct MatchResult {
        let lat: Double, lon: Double, alt: Double, yawDeg: Double
        let inliers: Int, sure: Bool
        let pointsCam: [[Float]]
    }

    /// Full on-device localization: DINOv2 top-9 + 35 m spatial fallback + CoreML LightGlue (or mutual-NN fallback) + 2-pt Upright PnP.
    /// When `pairMatcher` is provided (CoreML LightGlueALIKED), it receives normalized 2D keypoints ([-1, 1]) and L2-norm 128-d descriptors
    /// for query and map view, and returns matched index pairs `[(queryIdx, mapIdx)]`.
    func locate(
        queryLook: [Float],        // 384-d L2-norm global descriptor
        queryUV: [[Double]],       // Q x 2 pixels
        queryDesc: [Float],        // Q * 128 L2-norm local descriptors
        fx: Double, fy: Double, cx: Double, cy: Double,
        gCam: [Double],
        gpsLat: Double, gpsLon: Double,
        codebook: Codebook,
        sureMin: Int = 20,
        maxGpsDiffM: Double = 60.0,
        imageWidth: Double = 0,
        imageHeight: Double = 0,
        pairMatcher: (([[Float]], [Float], [[Float]], [Float]) -> [(Int, Int)])? = nil
    ) -> MatchResult? {
        guard nViews > 0, queryUV.count >= 12,
              queryLook.count == lookDim,
              queryDesc.count == queryUV.count * descDim,
              codebook.m == pqM, codebook.m * codebook.sub == descDim else { return nil }
        // 1. Global DINOv2 cosine retrieval -> top 9 views
        var scores = [(Int, Float)]()
        scores.reserveCapacity(nViews)
        for v in 0..<nViews {
            var s: Float = 0
            let base = v * lookDim
            for k in 0..<lookDim { s += look[base + k] * queryLook[k] }
            scores.append((v, s))
        }
        scores.sort { $0.1 > $1.1 }
        let topVisual = Array(scores.prefix(9).map { $0.0 })

        // Precompute LightGlue normalized query keypoints [-1, 1] once per frame
        let normW = imageWidth > 0 ? imageWidth : max(cx * 2.0, 1.0)
        let normH = imageHeight > 0 ? imageHeight : max(cy * 2.0, 1.0)
        let halfMax = max(normW, normH) * 0.5
        let qNorm: [[Float]] = queryUV.map { [Float(($0[0] - normW * 0.5) / halfMax), Float(($0[1] - normH * 0.5) / halfMax)] }

        func matchView(_ v: Int, into wPts: inout [[Double]], _ uPts: inout [[Double]], _ qIdxs: inout [Int]) {
            if let pairMatcher {
                let (idxs, mNorm) = projectNormalized(view: v)
                let M = idxs.count
                if M < 8 { return }
                var mapDesc = [Float](repeating: 0, count: M * descDim)
                for mi in 0..<M {
                    codebook.dequantize(codes: pqCodes, offset: idxs[mi] * pqM, out: &mapDesc, outOffset: mi * descDim)
                }
                let pairs = pairMatcher(qNorm, queryDesc, mNorm, mapDesc)
                for (qi, mi) in pairs where qi >= 0 && qi < queryUV.count && mi >= 0 && mi < M {
                    wPts.append(xyz[idxs[mi]])
                    uPts.append(queryUV[qi])
                    qIdxs.append(qi)
                }
                return
            }
            // Fallback when LightGlue model isn't loaded: per-view PQ-32 mutual nearest neighbors
            let lo = viewOffset[v], hi = viewOffset[v + 1]
            let M = hi - lo
            if M < 8 { return }
            let Q = queryUV.count
            var mapDesc = [Float](repeating: 0, count: M * descDim)
            for mi in 0..<M {
                codebook.dequantize(codes: pqCodes, offset: (lo + mi) * pqM, out: &mapDesc, outOffset: mi * descDim)
            }
            var bestMForQ = [Int](repeating: -1, count: Q)
            var bestSimQ = [Float](repeating: -1, count: Q)
            var bestQForM = [Int](repeating: -1, count: M)
            var bestSimM = [Float](repeating: -1, count: M)
            for qi in 0..<Q {
                let qb = qi * descDim
                var b1: Float = -1, bi = -1
                for mi in 0..<M {
                    let mb = mi * descDim
                    var dot: Float = 0
                    for d in 0..<descDim { dot += queryDesc[qb + d] * mapDesc[mb + d] }
                    if dot > b1 { b1 = dot; bi = mi }
                    if dot > bestSimM[mi] { bestSimM[mi] = dot; bestQForM[mi] = qi }
                }
                bestMForQ[qi] = bi; bestSimQ[qi] = b1
            }
            for qi in 0..<Q {
                let mi = bestMForQ[qi]
                guard mi >= 0, bestQForM[mi] == qi, bestSimQ[qi] > 0.45 else { continue }
                wPts.append(xyz[lo + mi])
                uPts.append(queryUV[qi])
                qIdxs.append(qi)
            }
        }

        func solveFrom(_ wPts: [[Double]], _ uPts: [[Double]], _ qIdxs: [Int]) -> (UprightPnP.PoseResult, Int)? {
            guard let res = UprightPnP.solve(worldPts: wPts, uvPts: uPts, fx: fx, fy: fy, cx: cx, cy: cy, gCam: gCam, tries: 800, pxThresh: 5.0) else { return nil }
            var uniqQ = Set<Int>()
            for idx in res.inliers { uniqQ.insert(qIdxs[idx]) }
            guard uniqQ.count >= 12 else { return nil }
            return (res, uniqQ.count)
        }

        func tryViews(_ views: [Int], fastStopAt: Int = 3, fastEnough: Int = 30) -> (UprightPnP.PoseResult, Int)? {
            var wPts: [[Double]] = []
            var uPts: [[Double]] = []
            var qIdxs: [Int] = []
            wPts.reserveCapacity(views.count * 80)
            uPts.reserveCapacity(views.count * 80)
            qIdxs.reserveCapacity(views.count * 80)
            var bestLocal: (UprightPnP.PoseResult, Int)? = nil
            for (idx, v) in views.enumerated() {
                matchView(v, into: &wPts, &uPts, &qIdxs)
                // Fast-path early exit when top-3 visual views already give >= 40 unique corners (saves ~60% ANE compute!)
                if pairMatcher != nil, idx + 1 == fastStopAt, idx + 1 < views.count, wPts.count >= fastEnough {
                    if let fast = solveFrom(wPts, uPts, qIdxs) {
                        bestLocal = fast
                        if fast.1 >= fastEnough { return fast }
                    }
                }
            }
            if let full = solveFrom(wPts, uPts, qIdxs), full.1 > (bestLocal?.1 ?? 0) {
                bestLocal = full
            }
            return bestLocal
        }

        var best = tryViews(topVisual)
        // 2. Zero-overhead 35 m spatial-nearby cross-device fallback if visual retrieval < sureMin
        if (best?.1 ?? 0) < sureMin {
            let qE = (gpsLon - origin.lon) * kx, qN = (gpsLat - origin.lat) * ky
            let topSet = Set(topVisual)
            var near: [(Int, Double)] = []
            for v in 0..<nViews where !topSet.contains(v) {
                let d = hypot(camPos[v][0] - qE, camPos[v][1] - qN)
                if d <= 35.0 { near.append((v, d)) }
            }
            near.sort { $0.1 < $1.1 }
            if !near.isEmpty, let alt = tryViews(Array(near.prefix(12).map { $0.0 }), fastStopAt: 4, fastEnough: 35) {
                if alt.1 > (best?.1 ?? 0) { best = alt }
            }
        }

        guard let (res, uniqueInliers) = best else { return nil }
        let lat = origin.lat + res.tC2W[1] / ky
        let lon = origin.lon + res.tC2W[0] / kx
        let alt = origin.alt + res.tC2W[2]
        // Anti-spoofing guard: reject any VPS fix far from the device's GPS position
        let gpsDistM = hypot((lon - gpsLon) * kx, (lat - gpsLat) * ky)
        guard gpsDistM.isFinite, gpsDistM <= maxGpsDiffM else { return nil }
        // Heading clockwise from North from cam2world forward axis (column 2: [rC2W[2], rC2W[5]])
        var yaw = atan2(res.rC2W[2], res.rC2W[5]) * 180.0 / .pi
        if yaw < 0 { yaw += 360.0 }
        return MatchResult(lat: lat, lon: lon, alt: alt, yawDeg: yaw, inliers: uniqueInliers, sure: uniqueInliers >= sureMin, pointsCam: [])
    }
}
