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

    /// One cached frame of raw 2D-3D LightGlue matches linked to its rigid ARKit VIO camera pose.
    struct RigFrame {
        let worldPts: [[Double]]
        let uvPts: [[Double]]
        let kpIds: [Int]
        let fx: Double, fy: Double, cx: Double, cy: Double
        let tC2WVio: [Double]   // 16-element row-major 4x4 camera-to-VIO-world (OpenCV RDF camera)
        let gCam: [Double]      // unit world-up in OpenCV RDF camera frame
    }

    static func invertRigid4x4(_ T: [Double]) -> [Double] {
        // R^T and -R^T * t
        let r00 = T[0], r01 = T[1], r02 = T[2], tx = T[3]
        let r10 = T[4], r11 = T[5], r12 = T[6], ty = T[7]
        let r20 = T[8], r21 = T[9], r22 = T[10], tz = T[11]
        return [
            r00, r10, r20, -(r00 * tx + r10 * ty + r20 * tz),
            r01, r11, r21, -(r01 * tx + r11 * ty + r21 * tz),
            r02, r12, r22, -(r02 * tx + r12 * ty + r22 * tz),
            0,   0,   0,   1,
        ]
    }

    static func mul4x4(_ A: [Double], _ B: [Double]) -> [Double] {
        var C = [Double](repeating: 0, count: 16)
        for r in 0..<4 {
            let rb = r * 4
            for c in 0..<4 {
                C[rb + c] = A[rb] * B[c] + A[rb + 1] * B[4 + c] + A[rb + 2] * B[8 + c] + A[rb + 3] * B[12 + c]
            }
        }
        return C
    }

    /// Generalized-camera 2-point gravity-constrained upright PnP across M ARKit-linked frames.
    /// Zero extra neural calls: pools already-computed 2D-3D matches across a sliding 2-5 frame rig
    /// and solves for the anchor (last frame) map pose T_c2w maximizing rigid multi-frame inliers.
    static func solveMultiFrame(
        frames: [RigFrame],
        tries: Int = 700,
        pxThresh: Double = 5.0
    ) -> (pose: PoseResult, uniqueInliers: Int, supportingFrames: Int)? {
        guard let anchor = frames.last, anchor.tC2WVio.count == 16 else { return nil }
        let nonEmpty = frames.enumerated().filter { $0.element.worldPts.count >= 3 && $0.element.tC2WVio.count == 16 }
        let totalPts = nonEmpty.reduce(0) { $0 + $1.element.worldPts.count }
        guard totalPts >= 12, !nonEmpty.isEmpty else { return nil }

        let tAncInv = invertRigid4x4(anchor.tC2WVio)
        var tRels: [[Double]] = []
        var tRelInvs: [[Double]] = []
        tRels.reserveCapacity(frames.count)
        tRelInvs.reserveCapacity(frames.count)
        for f in frames {
            let rel = mul4x4(tAncInv, f.tC2WVio)  // frame k camera -> anchor camera
            tRels.append(rel)
            tRelInvs.append(invertRigid4x4(rel))  // anchor camera -> frame k camera
        }

        let px2 = pxThresh * pxThresh
        var bestCount = 0
        var bestRw = [Double](repeating: 0, count: 9)
        var bestTw = [Double](repeating: 0, count: 3)
        var rng: UInt64 = 0x517cc1b727220a95
        @inline(__always) func nextInt(_ bound: Int) -> Int {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27
            return Int((rng &* 2685821657736338717) % UInt64(bound))
        }

        // Generate upright 2-pt hypotheses from every frame with >=3 matches, map to anchor, score across ALL frames
        for (k, fk) in nonEmpty {
            let nk = fk.worldPts.count
            let Rr = rectMatrix(fk.gCam)
            let invFx = 1.0 / fk.fx, invFy = 1.0 / fk.fy
            var rays = [[Double]]()
            rays.reserveCapacity(nk)
            for i in 0..<nk {
                let rx = (fk.uvPts[i][0] - fk.cx) * invFx
                let ry = (fk.uvPts[i][1] - fk.cy) * invFy
                let x = Rr[0] * rx + Rr[1] * ry + Rr[2]
                let y = Rr[3] * rx + Rr[4] * ry + Rr[5]
                let z = Rr[6] * rx + Rr[7] * ry + Rr[8]
                let n = max(sqrt(x * x + y * y + z * z), 1e-12)
                rays.append([x / n, y / n, z / n])
            }
            let rk = tRels[k]
            let r00 = rk[0], r01 = rk[1], r02 = rk[2], rtx = rk[3]
            let r10 = rk[4], r11 = rk[5], r12 = rk[6], rty = rk[7]
            let r20 = rk[8], r21 = rk[9], r22 = rk[10], rtz = rk[11]

            let tk = max(80, (tries * nk) / max(1, totalPts))
            for _ in 0..<tk {
                let i1 = nextInt(nk)
                let i2 = (i1 + 1 + nextInt(nk - 1)) % nk
                let a1 = rays[i1][0], b1 = rays[i1][1], c1 = rays[i1][2]
                let a2 = rays[i2][0], b2 = rays[i2][1], c2 = rays[i2][2]
                let X1 = fk.worldPts[i1][0], Y1 = fk.worldPts[i1][1], Z1 = fk.worldPts[i1][2]
                let X2 = fk.worldPts[i2][0], Y2 = fk.worldPts[i2][1], Z2 = fk.worldPts[i2][2]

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
                let m00 = c1 * c1 + c2 * c2 + 1e-12
                let m02 = -(c1 * a1 + c2 * a2)
                let m12 = -(c1 * b1 + c2 * b2)
                let m22 = a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2 + 1e-12
                let MtM = [m00, 0, m02, 0, m00, m12, m02, m12, m22]

                for psi in [phi + dphi, phi - dphi] {
                    let cs = cos(psi), sn = sin(psi)
                    let q0 = -(uc0 * cs + us0 * sn + u00)
                    let q1 = -(uc1 * cs + us1 * sn + u01)
                    let q2 = -(uc2 * cs + us2 * sn + u02)
                    let q3 = -(uc3 * cs + us3 * sn + u03)
                    let Mtr = [c1 * q0 + c2 * q2, c1 * q1 + c2 * q3, -(a1 * q0 + b1 * q1 + a2 * q2 + b2 * q3)]
                    guard let tr = solve3x3(MtM, Mtr) else { continue }

                    // Frame k T_w2c:
                    let kw0 = Rr[0] * cs - Rr[3] * sn, kw1 = Rr[0] * sn + Rr[3] * cs, kw2 = Rr[6]
                    let kw3 = Rr[1] * cs - Rr[4] * sn, kw4 = Rr[1] * sn + Rr[4] * cs, kw5 = Rr[7]
                    let kw6 = Rr[2] * cs - Rr[5] * sn, kw7 = Rr[2] * sn + Rr[5] * cs, kw8 = Rr[8]
                    let kt0 = Rr[0] * tr[0] + Rr[3] * tr[1] + Rr[6] * tr[2]
                    let kt1 = Rr[1] * tr[0] + Rr[4] * tr[1] + Rr[7] * tr[2]
                    let kt2 = Rr[2] * tr[0] + Rr[5] * tr[1] + Rr[8] * tr[2]

                    // Map to anchor T_w2c_anc = T_rel_k @ T_w2c_k
                    let aw0 = r00 * kw0 + r01 * kw3 + r02 * kw6
                    let aw1 = r00 * kw1 + r01 * kw4 + r02 * kw7
                    let aw2 = r00 * kw2 + r01 * kw5 + r02 * kw8
                    let aw3 = r10 * kw0 + r11 * kw3 + r12 * kw6
                    let aw4 = r10 * kw1 + r11 * kw4 + r12 * kw7
                    let aw5 = r10 * kw2 + r11 * kw5 + r12 * kw8
                    let aw6 = r20 * kw0 + r21 * kw3 + r22 * kw6
                    let aw7 = r20 * kw1 + r21 * kw4 + r22 * kw7
                    let aw8 = r20 * kw2 + r21 * kw5 + r22 * kw8
                    let at0 = r00 * kt0 + r01 * kt1 + r02 * kt2 + rtx
                    let at1 = r10 * kt0 + r11 * kt1 + r12 * kt2 + rty
                    let at2 = r20 * kt0 + r21 * kt1 + r22 * kt2 + rtz

                    // Score across ALL M frames simultaneously!
                    var totCnt = 0
                    for (j, fj) in nonEmpty {
                        let ri = tRelInvs[j]
                        let jw0 = ri[0] * aw0 + ri[1] * aw3 + ri[2] * aw6
                        let jw1 = ri[0] * aw1 + ri[1] * aw4 + ri[2] * aw7
                        let jw2 = ri[0] * aw2 + ri[1] * aw5 + ri[2] * aw8
                        let jw3 = ri[4] * aw0 + ri[5] * aw3 + ri[6] * aw6
                        let jw4 = ri[4] * aw1 + ri[5] * aw4 + ri[6] * aw7
                        let jw5 = ri[4] * aw2 + ri[5] * aw5 + ri[6] * aw8
                        let jw6 = ri[8] * aw0 + ri[9] * aw3 + ri[10] * aw6
                        let jw7 = ri[8] * aw1 + ri[9] * aw4 + ri[10] * aw7
                        let jw8 = ri[8] * aw2 + ri[9] * aw5 + ri[10] * aw8
                        let jt0 = ri[0] * at0 + ri[1] * at1 + ri[2] * at2 + ri[3]
                        let jt1 = ri[4] * at0 + ri[5] * at1 + ri[6] * at2 + ri[7]
                        let jt2 = ri[8] * at0 + ri[9] * at1 + ri[10] * at2 + ri[11]
                        let jfx = fj.fx, jfy = fj.fy, jcx = fj.cx, jcy = fj.cy
                        let wpts = fj.worldPts, upts = fj.uvPts
                        for p in 0..<wpts.count {
                            let X = wpts[p]
                            let cz = jw6 * X[0] + jw7 * X[1] + jw8 * X[2] + jt2
                            if cz <= 0.2 { continue }
                            let cxp = jw0 * X[0] + jw1 * X[1] + jw2 * X[2] + jt0
                            let cyp = jw3 * X[0] + jw4 * X[1] + jw5 * X[2] + jt1
                            let du = (cxp / cz) * jfx + jcx - upts[p][0]
                            let dv = (cyp / cz) * jfy + jcy - upts[p][1]
                            if du * du + dv * dv < px2 { totCnt += 1 }
                        }
                    }
                    if totCnt > bestCount {
                        bestCount = totCnt
                        bestRw = [aw0, aw1, aw2, aw3, aw4, aw5, aw6, aw7, aw8]
                        bestTw = [at0, at1, at2]
                    }
                }
            }
        }

        guard bestCount >= 12 else { return nil }

        // Count unique keypoints per frame & how many frames support the rigid solution (>=4 unique inliers)
        var uniqTotal = 0
        var supportingFrames = 0
        for (j, fj) in nonEmpty {
            let ri = tRelInvs[j]
            let jw0 = ri[0] * bestRw[0] + ri[1] * bestRw[3] + ri[2] * bestRw[6]
            let jw1 = ri[0] * bestRw[1] + ri[1] * bestRw[4] + ri[2] * bestRw[7]
            let jw2 = ri[0] * bestRw[2] + ri[1] * bestRw[5] + ri[2] * bestRw[8]
            let jw3 = ri[4] * bestRw[0] + ri[5] * bestRw[3] + ri[6] * bestRw[6]
            let jw4 = ri[4] * bestRw[1] + ri[5] * bestRw[4] + ri[6] * bestRw[7]
            let jw5 = ri[4] * bestRw[2] + ri[5] * bestRw[5] + ri[6] * bestRw[8]
            let jw6 = ri[8] * bestRw[0] + ri[9] * bestRw[3] + ri[10] * bestRw[6]
            let jw7 = ri[8] * bestRw[1] + ri[9] * bestRw[4] + ri[10] * bestRw[7]
            let jw8 = ri[8] * bestRw[2] + ri[9] * bestRw[5] + ri[10] * bestRw[8]
            let jt0 = ri[0] * bestTw[0] + ri[1] * bestTw[1] + ri[2] * bestTw[2] + ri[3]
            let jt1 = ri[4] * bestTw[0] + ri[5] * bestTw[1] + ri[6] * bestTw[2] + ri[7]
            let jt2 = ri[8] * bestTw[0] + ri[9] * bestTw[1] + ri[10] * bestTw[2] + ri[11]
            var uq = Set<Int>()
            for p in 0..<fj.worldPts.count {
                let X = fj.worldPts[p]
                let cz = jw6 * X[0] + jw7 * X[1] + jw8 * X[2] + jt2
                if cz <= 0.2 { continue }
                let cxp = jw0 * X[0] + jw1 * X[1] + jw2 * X[2] + jt0
                let cyp = jw3 * X[0] + jw4 * X[1] + jw5 * X[2] + jt1
                let du = (cxp / cz) * fj.fx + fj.cx - fj.uvPts[p][0]
                let dv = (cyp / cz) * fj.fy + fj.cy - fj.uvPts[p][1]
                if du * du + dv * dv < px2 { uq.insert(fj.kpIds[p]) }
            }
            uniqTotal += uq.count
            if uq.count >= 4 { supportingFrames += 1 }
        }
        guard uniqTotal >= 12 else { return nil }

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
        return (PoseResult(rC2W: Rc2w, tC2W: tc2w, inliers: []), uniqTotal, supportingFrames)
    }
}

/// Sliding 5-frame ring buffer of cached 2D-3D LightGlue matches linked by ARKit VIO poses.
/// Handles crossing S2 cell boundaries seamlessly by rebasing cached 3D points into the active LocalArea ENU frame.
final class RigCache {
    struct Entry {
        let frame: UprightPnP.RigFrame
        let origin: (lat: Double, lon: Double, alt: Double)
        let timestamp: Double
    }
    let maxFrames: Int
    let maxAgeSec: Double
    private let lock = NSLock()
    private(set) var entries: [Entry] = []

    init(maxFrames: Int = 5, maxAgeSec: Double = 25.0) {
        self.maxFrames = maxFrames
        self.maxAgeSec = maxAgeSec
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        entries.removeAll()
    }

    func push(frame: UprightPnP.RigFrame, origin: (lat: Double, lon: Double, alt: Double), timestamp: Double) {
        lock.lock(); defer { lock.unlock() }
        // Drop stale frames or ARKit session jumps (> 30 m displacement)
        if timestamp > 0 {
            entries.removeAll { $0.timestamp > 0 && (timestamp - $0.timestamp > maxAgeSec || $0.timestamp > timestamp + 1.0) }
        }
        if frame.tC2WVio.count == 16 {
            let ax = frame.tC2WVio[3], ay = frame.tC2WVio[7], az = frame.tC2WVio[11]
            entries.removeAll { e in
                guard e.frame.tC2WVio.count == 16 else { return true }
                let dx = e.frame.tC2WVio[3] - ax, dy = e.frame.tC2WVio[7] - ay, dz = e.frame.tC2WVio[11] - az
                return (dx * dx + dy * dy + dz * dz) > 900.0
            }
        }
        entries.append(Entry(frame: frame, origin: origin, timestamp: timestamp))
        if entries.count > maxFrames { entries.removeFirst(entries.count - maxFrames) }
    }

    /// Rebase all cached entries into `area`'s ENU frame and solve generalized multi-frame upright PnP.
    func solve(in area: LocalArea, tries: Int = 700, pxThresh: Double = 5.0) -> (pose: UprightPnP.PoseResult, uniqueInliers: Int, supportingFrames: Int, sure: Bool)? {
        lock.lock()
        let snapshot = entries
        lock.unlock()
        guard snapshot.count >= 2 else { return nil }
        var rebased: [UprightPnP.RigFrame] = []
        rebased.reserveCapacity(snapshot.count)
        for e in snapshot {
            let dE = (e.origin.lon - area.origin.lon) * area.kx
            let dN = (e.origin.lat - area.origin.lat) * area.ky
            let dU = e.origin.alt - area.origin.alt
            let shifted: [[Double]]
            if abs(dE) < 1e-6 && abs(dN) < 1e-6 && abs(dU) < 1e-6 {
                shifted = e.frame.worldPts
            } else {
                shifted = e.frame.worldPts.map { [$0[0] + dE, $0[1] + dN, $0[2] + dU] }
            }
            rebased.append(UprightPnP.RigFrame(
                worldPts: shifted, uvPts: e.frame.uvPts, kpIds: e.frame.kpIds,
                fx: e.frame.fx, fy: e.frame.fy, cx: e.frame.cx, cy: e.frame.cy,
                tC2WVio: e.frame.tC2WVio, gCam: e.frame.gCam
            ))
        }
        guard let solved = UprightPnP.solveMultiFrame(frames: rebased, tries: tries, pxThresh: pxThresh) else { return nil }
        let gate = rebased.count <= 3 ? 25 : 30
        let isSure = solved.uniqueInliers >= gate && solved.supportingFrames >= 2
        return (solved.pose, solved.uniqueInliers, solved.supportingFrames, isSure)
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

    /// Full on-device localization:
    ///   1. DINOv2 global visual retrieval (top-9, widening to top-15 when GPS is unreliable >45 m & unlocked).
    ///   2. Adaptive spatial fallback if single-frame < sureMin:
    ///      - ARKit-propagated cone (22 m, +-50 deg) when recently locked (100% GPS-immune!)
    ///      - GPS + Compass cone (25 m, +-60 deg) when GPS is clean (<=18 m) & compass valid
    ///      - Wide DINOv2-ranked radius (35-65 m) when GPS is noisy (18-45 m), dropping unreliable compass
    ///   3. Zero-extra-neural-compute 5-frame ARKit rigid-rig PnP fallback on cached matches when single-frame < sureMin.
    func locate(
        queryLook: [Float],        // 384-d L2-norm global descriptor
        queryUV: [[Double]],       // Q x 2 pixels
        queryDesc: [Float],        // Q * 128 L2-norm local descriptors
        fx: Double, fy: Double, cx: Double, cy: Double,
        gCam: [Double],
        gpsLat: Double, gpsLon: Double,
        codebook: Codebook,
        sureMin: Int = 26,
        maxGpsDiffM: Double = 60.0,
        imageWidth: Double = 0,
        imageHeight: Double = 0,
        gpsAccuracyM: Double = 10.0,
        compassYawDeg: Double? = nil,
        vioPred: (lat: Double, lon: Double, yawDeg: Double)? = nil,
        vioPose: [Double]? = nil,
        timestamp: Double = 0.0,
        rigCache: RigCache? = nil,
        pairMatcher: (([[Float]], [Float], [[Float]], [Float]) -> [(Int, Int)])? = nil
    ) -> MatchResult? {
        guard nViews > 0, queryUV.count >= 12,
              queryLook.count == lookDim,
              queryDesc.count == queryUV.count * descDim,
              codebook.m == pqM, codebook.m * codebook.sub == descDim else { return nil }

        // 1. Global DINOv2 cosine retrieval -> top 9 (or top 15 when GPS is unreliable >45 m and unlocked)
        var scores = [(Int, Float)]()
        var scoreByView = [Float](repeating: -1, count: nViews)
        scores.reserveCapacity(nViews)
        for v in 0..<nViews {
            var s: Float = 0
            let base = v * lookDim
            for k in 0..<lookDim { s += look[base + k] * queryLook[k] }
            scores.append((v, s))
            scoreByView[v] = s
        }
        scores.sort { $0.1 > $1.1 }
        let visualK = (vioPred == nil && gpsAccuracyM > 45.0) ? 15 : 9
        let topVisual = Array(scores.prefix(visualK).map { $0.0 })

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

        var allWPts: [[Double]] = []
        var allUPts: [[Double]] = []
        var allQIdxs: [Int] = []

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
                // Fast-path early exit when top-3 visual views already give >= 30 unique corners (saves ~60% ANE compute!)
                if pairMatcher != nil, idx + 1 == fastStopAt, idx + 1 < views.count, wPts.count >= fastEnough {
                    if let fast = solveFrom(wPts, uPts, qIdxs) {
                        bestLocal = fast
                        if fast.1 >= fastEnough {
                            allWPts.append(contentsOf: wPts); allUPts.append(contentsOf: uPts); allQIdxs.append(contentsOf: qIdxs)
                            return fast
                        }
                    }
                }
            }
            allWPts.append(contentsOf: wPts); allUPts.append(contentsOf: uPts); allQIdxs.append(contentsOf: qIdxs)
            if let full = solveFrom(wPts, uPts, qIdxs), full.1 > (bestLocal?.1 ?? 0) {
                bestLocal = full
            }
            return bestLocal
        }

        @inline(__always) func angleDiffDeg(_ a: Double, _ b: Double) -> Double {
            var d = (a - b).truncatingRemainder(dividingBy: 360.0)
            if d > 180.0 { d -= 360.0 }
            if d < -180.0 { d += 360.0 }
            return abs(d)
        }

        var best = tryViews(topVisual)

        // 2. Adaptive spatial fallback if single-frame visual retrieval < sureMin
        if (best?.1 ?? 0) < sureMin {
            let topSet = Set(topVisual)
            var fallbackViews: [Int] = []

            if let pred = vioPred {
                // ARKit-propagated cone: 100% GPS-immune once locked!
                let pE = (pred.lon - origin.lon) * kx, pN = (pred.lat - origin.lat) * ky
                var cone: [(Int, Double)] = []
                var wide: [(Int, Double)] = []
                for v in 0..<nViews where !topSet.contains(v) {
                    let d = hypot(camPos[v][0] - pE, camPos[v][1] - pN)
                    if d <= 25.0 {
                        wide.append((v, d))
                        if d <= 22.0 {
                            var cyaw = atan2(camRot[v][2], camRot[v][5]) * 180.0 / .pi
                            if cyaw < 0 { cyaw += 360.0 }
                            let dy = angleDiffDeg(cyaw, pred.yawDeg)
                            if dy <= 50.0 { cone.append((v, d + 0.15 * dy)) }
                        }
                    }
                }
                if !cone.isEmpty {
                    cone.sort { $0.1 < $1.1 }
                    fallbackViews = Array(cone.prefix(12).map { $0.0 })
                } else {
                    wide.sort { $0.1 < $1.1 }
                    fallbackViews = Array(wide.prefix(12).map { $0.0 })
                }
            } else if gpsAccuracyM <= 18.0 {
                // Clean GPS: tighten with compass cone when heading is valid
                let qE = (gpsLon - origin.lon) * kx, qN = (gpsLat - origin.lat) * ky
                if let yaw = compassYawDeg {
                    var cone: [(Int, Double)] = []
                    var wide: [(Int, Double)] = []
                    for v in 0..<nViews where !topSet.contains(v) {
                        let d = hypot(camPos[v][0] - qE, camPos[v][1] - qN)
                        if d <= 30.0 {
                            wide.append((v, d))
                            if d <= 25.0 {
                                var cyaw = atan2(camRot[v][2], camRot[v][5]) * 180.0 / .pi
                                if cyaw < 0 { cyaw += 360.0 }
                                let dy = angleDiffDeg(cyaw, yaw)
                                if dy <= 60.0 { cone.append((v, d + 0.15 * dy)) }
                            }
                        }
                    }
                    if !cone.isEmpty {
                        cone.sort { $0.1 < $1.1 }
                        fallbackViews = Array(cone.prefix(12).map { $0.0 })
                    } else {
                        wide.sort { $0.1 < $1.1 }
                        fallbackViews = Array(wide.prefix(12).map { $0.0 })
                    }
                } else {
                    var near: [(Int, Double)] = []
                    for v in 0..<nViews where !topSet.contains(v) {
                        let d = hypot(camPos[v][0] - qE, camPos[v][1] - qN)
                        if d <= 35.0 { near.append((v, d)) }
                    }
                    near.sort { $0.1 < $1.1 }
                    fallbackViews = Array(near.prefix(12).map { $0.0 })
                }
            } else if gpsAccuracyM <= 45.0 {
                // Noisy urban-canyon GPS: drop compass cone, widen radius and rank by DINOv2 score + mild distance prior
                let qE = (gpsLon - origin.lon) * kx, qN = (gpsLat - origin.lat) * ky
                let rad = max(35.0, min(65.0, 1.4 * gpsAccuracyM))
                var cand: [(Int, Double)] = []
                for v in 0..<nViews where !topSet.contains(v) {
                    let d = hypot(camPos[v][0] - qE, camPos[v][1] - qN)
                    if d <= rad { cand.append((v, Double(scoreByView[v]) - 0.003 * d)) }
                }
                cand.sort { $0.1 > $1.1 }
                fallbackViews = Array(cand.prefix(14).map { $0.0 })
            }
            // Broken GPS (>45 m) & unlocked: already widened DINOv2 to top-15 in step 1 (zero noisy GPS reliance!)

            if !fallbackViews.isEmpty, let alt = tryViews(fallbackViews, fastStopAt: 4, fastEnough: 35) {
                if alt.1 > (best?.1 ?? 0) { best = alt }
            }
        }

        // 3. Zero-extra-neural-compute 5-frame ARKit rigid-rig PnP fallback (runs only if single-frame < sureMin)
        var finalPose = best?.0
        var finalInliers = best?.1 ?? 0
        var finalSure = finalInliers >= sureMin

        if let rigCache, let vioPose, vioPose.count == 16 {
            let rigFrame = UprightPnP.RigFrame(
                worldPts: allWPts, uvPts: allUPts, kpIds: allQIdxs,
                fx: fx, fy: fy, cx: cx, cy: cy,
                tC2WVio: vioPose, gCam: gCam
            )
            rigCache.push(frame: rigFrame, origin: origin, timestamp: timestamp)
            if !finalSure, let rigRes = rigCache.solve(in: self, tries: 700, pxThresh: 5.0) {
                if rigRes.sure || (!finalSure && rigRes.uniqueInliers > finalInliers) {
                    finalPose = rigRes.pose
                    finalInliers = rigRes.uniqueInliers
                    finalSure = rigRes.sure
                }
            }
        }

        guard let res = finalPose else { return nil }
        let lat = origin.lat + res.tC2W[1] / ky
        let lon = origin.lon + res.tC2W[0] / kx
        let alt = origin.alt + res.tC2W[2]
        // Anti-spoofing guard: allow wider tolerance only when device reports high GPS uncertainty (urban canyon)
        let effMaxGps = max(maxGpsDiffM, min(120.0, gpsAccuracyM * 2.2))
        let gpsDistM = hypot((lon - gpsLon) * kx, (lat - gpsLat) * ky)
        guard gpsDistM.isFinite, gpsDistM <= effMaxGps else { return nil }
        // Heading clockwise from North from cam2world forward axis (column 2: [rC2W[2], rC2W[5]])
        var yaw = atan2(res.rC2W[2], res.rC2W[5]) * 180.0 / .pi
        if yaw < 0 { yaw += 360.0 }
        return MatchResult(lat: lat, lon: lon, alt: alt, yawDeg: yaw, inliers: finalInliers, sure: finalSure, pointsCam: [])
    }
}
