import CoreImage
import CoreML
import CryptoKit
import Foundation

/// On-device iOS VPS runner:
///   1. Downloads `index.json` (~5 KB) at startup, fails fast in <1 ms if the user's region isn't mapped,
///      and streams only nearby S2 `.cbin` cells on demand as the user walks (cached offline, 24-cell LRU RAM cap).
///   2. Verifies optional SHA-256 checksums and enforces a 5 MB per-tile cap before parsing.
///   3. Runs bundled CoreML `DINOv2Look.mlpackage` + `ALIKEDLocal.mlpackage` on Apple Neural Engine (~40 ms).
///   4. Calls pure-Swift `LocalArea.locate` (PQ-32 dequant + mutual-NN + 2-pt Upright PnP) with zero server compute.
final class LocalVPSRunner {
    struct Manifest: Decodable {
        let level: Int
        let codebook: String
        let cells: [String]
        let files: [String: [String]]
        let sha256: [String: String]?
    }

    private let baseURL: URL
    private let cacheDir: URL
    private let index = Guarded<Manifest?>(nil)  // read by the GPS updates while a photo is being worked on
    private var manifest: Manifest? { get { index.get() } set { index.set(newValue) } }
    private let turn = Turn(), restart = Guarded(false)
    private var codebook: Codebook?
    private var loadedCells: [String: [MobileCell]] = [:]
    private var loadedOrder: [String] = []
    private let maxMemoryCells = 24       // ~12 MB RAM cap so older 3 GB iPhones (XR / SE 2) never jetsam
    private let maxTileBytes = 5_242_880  // 5 MB hard cap per downloaded tile for safety
    private var activeAreaKey: [String] = []
    private var activeArea: LocalArea?
    private let rigCache = RigCache(maxFrames: 5, maxAgeSec: 25.0)
    private var dinoModel: MLModel?
    private var alikedLandModel: MLModel?
    private var alikedPortModel: MLModel?
    private var lightGlueModel: MLModel?
    private var modelLoadTask: Task<(MLModel?, MLModel?, MLModel?, MLModel?), Never>?
    private let ci = CIContext()

    init?(cdnURLString: String) {
        let trimmed = cdnURLString.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let u = URL(string: trimmed), u.host != nil else { return nil }
        self.baseURL = u
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        self.cacheDir = caches.appendingPathComponent("CornerstoneS2Cache", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        // Load CoreML models off the main thread so tapping Start never freezes UI
        self.modelLoadTask = Task.detached(priority: .userInitiated) {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .all
            func load(_ name: String) -> MLModel? {
                if let c = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
                    return try? MLModel(contentsOf: c, configuration: cfg)
                }
                if let p = Bundle.main.url(forResource: name, withExtension: "mlpackage"),
                   let c = try? MLModel.compileModel(at: p) {
                    return try? MLModel(contentsOf: c, configuration: cfg)
                }
                return nil
            }
            return (load("DINOv2Look"), load("ALIKEDLocal"), load("ALIKEDLocalPortrait"), load("LightGlueALIKED"))
        }
    }

    /// Non-blocking check that CoreML bundles exist in the app target (never blocks main thread).
    var modelsReady: Bool {
        if dinoModel != nil && (alikedLandModel != nil || alikedPortModel != nil) { return true }
        let hasD = Bundle.main.url(forResource: "DINOv2Look", withExtension: "mlmodelc") != nil || Bundle.main.url(forResource: "DINOv2Look", withExtension: "mlpackage") != nil
        let hasA = Bundle.main.url(forResource: "ALIKEDLocal", withExtension: "mlmodelc") != nil || Bundle.main.url(forResource: "ALIKEDLocal", withExtension: "mlpackage") != nil
        return hasD && hasA
    }

    private func ensureModelsLoaded() async -> (MLModel, MLModel?, MLModel?, MLModel?)? {
        if let d = dinoModel, (alikedLandModel != nil || alikedPortModel != nil) { return (d, alikedLandModel, alikedPortModel, lightGlueModel) }
        if let task = modelLoadTask {
            let (d, al, ap, lg) = await task.value
            dinoModel = d; alikedLandModel = al; alikedPortModel = ap; lightGlueModel = lg; modelLoadTask = nil
        }
        guard let d = dinoModel, (alikedLandModel != nil || alikedPortModel != nil) else { return nil }
        return (d, alikedLandModel, alikedPortModel, lightGlueModel)
    }

    private func verifyDigest(_ data: Data, expectedHex: String?) -> Bool {
        guard data.count <= maxTileBytes else { return false }
        guard let expectedHex, !expectedHex.isEmpty else { return true }
        let hex = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return hex == expectedHex.lowercased()
    }

    private func fetchCached(relPath: String, preferFresh: Bool = false, expectedSHA256: String? = nil) async throws -> Data {
        let safeName = relPath.replacingOccurrences(of: "/", with: "_")
        let local = cacheDir.appendingPathComponent(safeName)
        if !preferFresh, let d = try? Data(contentsOf: local), !d.isEmpty, verifyDigest(d, expectedHex: expectedSHA256) { return d }
        let url = baseURL.appendingPathComponent(relPath)
        var req = URLRequest(url: url, timeoutInterval: preferFresh ? 3.5 : 10.0)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        if let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode), !data.isEmpty,
           verifyDigest(data, expectedHex: expectedSHA256) {
            try? data.write(to: local, options: .atomic)
            return data
        }
        if let d = try? Data(contentsOf: local), !d.isEmpty, verifyDigest(d, expectedHex: expectedSHA256) { return d }  // offline fallback
        throw URLError(.notConnectedToInternet)
    }

    /// Non-blocking O(1) manifest check (<0.1 ms) for fast "Not mapped" UI feedback on GPS updates.
    /// Returns `nil` before `index.json` has loaded, `true` if any mapped S2 cell is within `radiusM`, else `false`.
    func isLocationMapped(lat: Double, lon: Double, radiusM: Double = 35.0) -> Bool? {
        guard let manifest else { return nil }
        let wanted = S2.around(lat: lat, lon: lon, metres: radiusM, level: manifest.level)
        return wanted.contains { manifest.files[$0] != nil }
    }

    /// Prefetch manifest, fail fast if this region isn't mapped, and stream only nearby S2 cells on demand.
    func prepareArea(lat: Double, lon: Double, radiusM: Double = 60.0) async throws -> LocalArea? {
        if manifest == nil {
            let idxData = try await fetchCached(relPath: "index.json", preferFresh: true)
            manifest = try JSONDecoder().decode(Manifest.self, from: idxData)
        }
        guard let manifest else { return nil }
        // Fail fast BEFORE downloading codebook or any tile if this GPS region has zero mapped S2 cells!
        let wanted = S2.around(lat: lat, lon: lon, metres: radiusM, level: manifest.level).filter { manifest.files[$0] != nil }
        guard !wanted.isEmpty else { return nil }

        if codebook == nil {
            let cbData = try await fetchCached(relPath: manifest.codebook, expectedSHA256: manifest.sha256?[manifest.codebook])
            guard let cb = Codebook(bytes: cbData) else { throw URLError(.cannotDecodeContentData) }
            codebook = cb
        }
        if wanted == activeAreaKey, let area = activeArea { return area }

        var cells: [MobileCell] = []
        var allCellsComplete = true
        for tok in wanted {
            if let cached = loadedCells[tok] {
                cells.append(contentsOf: cached)
                loadedOrder.removeAll { $0 == tok }; loadedOrder.append(tok)  // used just now, so the last to go
                continue
            }
            let expectedFiles = manifest.files[tok] ?? []
            var parsed: [MobileCell] = []
            for fname in expectedFiles {
                if let d = try? await fetchCached(relPath: fname, expectedSHA256: manifest.sha256?[fname]), let cell = MobileCell(bytes: d) {
                    parsed.append(cell)
                }
            }
            if !parsed.isEmpty {
                cells.append(contentsOf: parsed)
            }
            // Only cache the cell in RAM once EVERY .cbin file in that cell succeeded; partial downloads retry next tick!
            if parsed.count == expectedFiles.count && !parsed.isEmpty {
                loadedCells[tok] = parsed
                loadedOrder.removeAll { $0 == tok }
                loadedOrder.append(tok)
                while loadedOrder.count > maxMemoryCells, let i = loadedOrder.firstIndex(where: { !wanted.contains($0) }) {
                    loadedCells.removeValue(forKey: loadedOrder.remove(at: i))
                }
            } else {
                allCellsComplete = false
            }
        }
        guard !cells.isEmpty else { throw URLError(.notConnectedToInternet) }  // mapped, but nothing arrived: not the same as unmapped
        for tok in wanted where keystones.index(forKey: tok) == nil { if let c = loadedCells[tok] { keystones.updateValue(Self.keystone(tok, c), forKey: tok) } }
        corners.set(keystones.values.compactMap { $0 })
        let area = LocalArea(cells: cells)
        // Only lock activeAreaKey when every tile downloaded cleanly so partial cells retry on the next tick
        if allCellsComplete {
            activeAreaKey = wanted
            activeArea = area
        } else {
            activeAreaKey = []
            activeArea = nil
        }
        return area
    }

    /// The corner to find in every square loaded so far.
    struct Spot: Equatable { let square: String, lat, lon, up: Double }
    private var keystones: [String: Spot?] = [:]
    private let corners = Guarded<[Spot]>([])
    var spots: [Spot] { corners.get() }
    private static func keystone(_ token: String, _ cells: [MobileCell]) -> Spot? {
        guard let c = cells.max(by: { $0.nPts < $1.nPts }) else { return nil }
        let points = (0..<c.nPts).map { i in (0..<3).map { Double(c.xyzQ[i * 3 + $0]) * c.step } }, cameras = (0..<c.nViews).map { i in [3, 7, 11].map { Double(c.c2w[i * 16 + $0]) } }
        guard let k = Keystone.pick(points: points, cameras: cameras) else { return nil }
        return Spot(square: token, lat: c.origin.lat + (k[1] + c.mid.y) / 110574, lon: c.origin.lon + (k[0] + c.mid.x) / (111320 * cos(c.origin.lat * .pi / 180)), up: c.origin.alt + c.mid.z + k[2])
    }

    /// Which build of the public map a square is: the start of its files' checksums. Empty if it is not mapped.
    func version(_ token: String) -> String {
        guard let m = manifest, let files = m.files[token] else { return "" }
        return String(files.compactMap { m.sha256?[$0]?.prefix(8) }.joined().prefix(16))
    }

    private struct LetterboxFrame {
        let array: MLMultiArray
        let scaledW: Double
        let scaledH: Double
        let x0: Int, y0: Int, x1: Int, y1: Int
        let meanLuma: Float
    }

    /// Aspect-preserving letterbox into (width, height): preserves square pixels in BOTH portrait and landscape
    /// so ALIKED convolutions see undistorted geometry AND fx == fy stays mathematically exact!
    private func renderRGBLetterbox(_ image: CIImage, width: Int, height: Int, normalizeImageNet: Bool) -> LetterboxFrame? {
        let srcW = max(Double(image.extent.width), 1.0), srcH = max(Double(image.extent.height), 1.0)
        let s = min(Double(width) / srcW, Double(height) / srcH)
        let sw = max(1, Int(round(srcW * s))), sh = max(1, Int(round(srcH * s)))
        let padX = (width - sw) / 2, padY = (height - sh) / 2

        let scaled = image.transformed(
            by: CGAffineTransform(translationX: -image.extent.origin.x, y: -image.extent.origin.y)
                .concatenating(CGAffineTransform(scaleX: CGFloat(Double(sw) / srcW), y: CGFloat(Double(sh) / srcH)))
        )
        var rgba = [UInt8](repeating: 0, count: sw * sh * 4)
        ci.render(scaled, toBitmap: &rgba, rowBytes: sw * 4, bounds: CGRect(x: 0, y: 0, width: sw, height: sh), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)

        guard let arr = try? MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: .float32) else { return nil }
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let hw = width * height
        // Fill neutral background (ImageNet mean = 0.0 after norm; 0.5 mid-gray for ALIKED)
        let padVal: Float = normalizeImageNet ? 0.0 : 0.5
        for i in 0..<(3 * hw) { ptr[i] = padVal }

        let mean: [Float] = normalizeImageNet ? [0.485, 0.456, 0.406] : [0, 0, 0]
        let std: [Float] = normalizeImageNet ? [0.229, 0.224, 0.225] : [1, 1, 1]
        var lumaSum: Float = 0
        for y in 0..<sh {
            let dstRow = (padY + y) * width + padX
            let srcRow = y * sw
            for x in 0..<sw {
                let si = (srcRow + x) * 4, di = dstRow + x
                let r = Float(rgba[si]) / 255.0
                let g = Float(rgba[si + 1]) / 255.0
                let b = Float(rgba[si + 2]) / 255.0
                lumaSum += 0.299 * r + 0.587 * g + 0.114 * b
                ptr[di] = (r - mean[0]) / std[0]
                ptr[hw + di] = (g - mean[1]) / std[1]
                ptr[2 * hw + di] = (b - mean[2]) / std[2]
            }
        }
        let meanLuma = lumaSum / Float(max(sw * sh, 1))
        return LetterboxFrame(array: arr, scaledW: Double(sw), scaledH: Double(sh), x0: padX, y0: padY, x1: padX + sw, y1: padY + sh, meanLuma: meanLuma)
    }

    /// Automatic <1 ms CoreImage gamma + contrast lift for pitch-dark / night frames (leaves daytime untouched).
    private func boostLowLight(_ image: CIImage) -> CIImage {
        let gamma = image.applyingFilter("CIGammaAdjust", parameters: ["inputPower": 0.55])
        return gamma.applyingFilter("CIColorControls", parameters: ["inputContrast": 1.22, "inputSaturation": 1.0])
    }

    /// Safely extract a flat row-major [Float] from any CoreML MLMultiArray — handles non-contiguous strides,
    /// float32, float16 (arm64), and double without ever misreading padded memory gaps on a real iPhone.
    private func readFloats(_ arr: MLMultiArray) -> [Float] {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        let total = shape.reduce(1, *)
        guard total > 0 else { return [] }

        var expectedStride = 1
        var isContiguous = (shape.count == strides.count)
        if isContiguous {
            for d in stride(from: shape.count - 1, through: 0, by: -1) {
                if shape[d] > 1 && strides[d] != expectedStride {
                    isContiguous = false
                    break
                }
                expectedStride *= shape[d]
            }
        }

        if isContiguous {
            if arr.dataType == .float32 {
                let p = arr.dataPointer.assumingMemoryBound(to: Float.self)
                return Array(UnsafeBufferPointer(start: p, count: total))
            }
            #if arch(arm64)
            if arr.dataType == .float16 {
                let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
                return (0..<total).map { Float(p[$0]) }
            }
            #endif
        }

        // Strided / generic fallback: compute exact element offset from shape & strides
        var out = [Float](repeating: 0, count: total)
        let dims = shape.count
        var coords = [Int](repeating: 0, count: dims)
        let f32Ptr = arr.dataType == .float32 ? arr.dataPointer.assumingMemoryBound(to: Float.self) : nil
        #if arch(arm64)
        let f16Ptr = arr.dataType == .float16 ? arr.dataPointer.assumingMemoryBound(to: Float16.self) : nil
        #endif
        for idx in 0..<total {
            var off = 0
            for d in 0..<dims { off += coords[d] * strides[d] }
            if let p = f32Ptr {
                out[idx] = p[off]
            } else {
                #if arch(arm64)
                if let p16 = f16Ptr {
                    out[idx] = Float(p16[off])
                } else {
                    out[idx] = arr[off].floatValue
                }
                #else
                out[idx] = arr[off].floatValue
                #endif
            }
            for d in stride(from: dims - 1, through: 0, by: -1) {
                coords[d] += 1
                if coords[d] < shape[d] { break }
                coords[d] = 0
            }
        }
        return out
    }

    /// Run static 500x500 CoreML LightGlueALIKED on one (query, mapView) pair with explicit padding masks.
    private func matchLightGlue(_ model: MLModel, qNorm: [[Float]], qDesc: [Float], mNorm: [[Float]], mDesc: [Float]) -> [(Int, Int)] {
        let N = 500, D = 128
        let nq = min(qNorm.count, N), nm = min(mNorm.count, N)
        guard nq >= 8, nm >= 8,
              let k0 = try? MLMultiArray(shape: [1, NSNumber(value: N), 2], dataType: .float32),
              let d0 = try? MLMultiArray(shape: [1, NSNumber(value: N), NSNumber(value: D)], dataType: .float32),
              let m0 = try? MLMultiArray(shape: [1, NSNumber(value: N)], dataType: .float32),
              let k1 = try? MLMultiArray(shape: [1, NSNumber(value: N), 2], dataType: .float32),
              let d1 = try? MLMultiArray(shape: [1, NSNumber(value: N), NSNumber(value: D)], dataType: .float32),
              let m1 = try? MLMultiArray(shape: [1, NSNumber(value: N)], dataType: .float32) else { return [] }

        let k0p = k0.dataPointer.assumingMemoryBound(to: Float.self)
        let d0p = d0.dataPointer.assumingMemoryBound(to: Float.self)
        let m0p = m0.dataPointer.assumingMemoryBound(to: Float.self)
        let k1p = k1.dataPointer.assumingMemoryBound(to: Float.self)
        let d1p = d1.dataPointer.assumingMemoryBound(to: Float.self)
        let m1p = m1.dataPointer.assumingMemoryBound(to: Float.self)

        k0p.initialize(repeating: 0, count: N * 2)
        d0p.initialize(repeating: 0, count: N * D)
        m0p.initialize(repeating: 0, count: N)
        k1p.initialize(repeating: 0, count: N * 2)
        d1p.initialize(repeating: 0, count: N * D)
        m1p.initialize(repeating: 0, count: N)

        for i in 0..<nq {
            k0p[i * 2] = qNorm[i][0]; k0p[i * 2 + 1] = qNorm[i][1]
            m0p[i] = 1.0
            let b = i * D
            for c in 0..<D { d0p[b + c] = qDesc[b + c] }
        }
        for i in 0..<nm {
            k1p[i * 2] = mNorm[i][0]; k1p[i * 2 + 1] = mNorm[i][1]
            m1p[i] = 1.0
            let b = i * D
            for c in 0..<D { d1p[b + c] = mDesc[b + c] }
        }

        let inputs: [String: Any] = ["kpts0": k0, "desc0": d0, "mask0": m0, "kpts1": k1, "desc1": d1, "mask1": m1]
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: inputs),
              let out = try? model.prediction(from: provider),
              let matchArr = out.featureValue(for: "matches0")?.multiArrayValue else { return [] }

        let mp = readFloats(matchArr)
        var pairs: [(Int, Int)] = []
        pairs.reserveCapacity(128)
        for qi in 0..<min(nq, mp.count) {
            let raw = mp[qi]
            if raw >= -0.25 {
                let mi = Int(raw.rounded())
                if mi >= 0 && mi < nm { pairs.append((qi, mi)) }
            }
        }
        return pairs
    }

    /// Clear the 5-frame ARKit rigid-rig match cache (call on session start/stop/interruption). It happens before the next photo, so a photo
    /// still being worked on cannot put a frame of the old ARKit world into the new one.
    func resetRigCache() { restart.set(true) }

    /// Ultra-fast (<0.2 ms) center-crop Y-plane sharpness score for zero-retain Lucky Imaging on live ARFrames.
    /// Returns (sharpness, meanLuma01) without allocating or retaining the CVPixelBuffer.
    static func frameSharpnessAndLuma(_ buffer: CVPixelBuffer) -> (sharpness: Double, luma: Double) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return (0, 0.5) }
        let w = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let h = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let bpr = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        guard w >= 64, h >= 64 else { return (0, 0.5) }
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let x0 = w / 6, x1 = (w * 5) / 6
        let y0 = h / 6, y1 = (h * 5) / 6
        let stepX = max(2, (x1 - x0) / 32)
        let stepY = max(2, (y1 - y0) / 32)
        var gradSum: Double = 0
        var lumaSum: Double = 0
        var count: Double = 0
        var y = y0 + stepY
        while y < y1 - stepY {
            let row = y * bpr
            let rowPrev = (y - stepY) * bpr
            let rowNext = (y + stepY) * bpr
            var x = x0 + stepX
            while x < x1 - stepX {
                let c = Double(ptr[row + x])
                let gx = Double(ptr[row + x + stepX]) - Double(ptr[row + x - stepX])
                let gy = Double(ptr[rowNext + x]) - Double(ptr[rowPrev + x])
                gradSum += gx * gx + gy * gy
                lumaSum += c
                count += 1
                x += stepX
            }
            y += stepY
        }
        guard count > 0 else { return (0, 0.5) }
        return (gradSum / count, (lumaSum / count) / 255.0)
    }

    /// Run full on-device localization for one upright CIImage (portrait or landscape). Returns MatchResult + elapsed ms.
    func localize(
        uprightImage: CIImage,
        fovDeg: Double,
        gCam: [Double],
        lat: Double,
        lon: Double,
        gpsAccuracyM: Double = 10.0,
        compassYawDeg: Double? = nil,
        vioPred: (lat: Double, lon: Double, yawDeg: Double)? = nil,
        vioPose: [Double]? = nil,
        timestamp: Double = 0.0
    ) async -> (LocalArea.MatchResult?, Double, String) {
        await turn.take()
        if restart.swap(false) { rigCache.reset() }
        let answer = await match(uprightImage, fovDeg, gCam, lat, lon, gpsAccuracyM, compassYawDeg, vioPred, vioPose, timestamp)
        await turn.give()
        return answer
    }

    private func match(
        _ uprightImage: CIImage, _ fovDeg: Double, _ gCam: [Double], _ lat: Double, _ lon: Double, _ gpsAccuracyM: Double,
        _ compassYawDeg: Double?, _ vioPred: (lat: Double, lon: Double, yawDeg: Double)?, _ vioPose: [Double]?, _ timestamp: Double
    ) async -> (LocalArea.MatchResult?, Double, String) {
        let t0 = Date()
        guard let (dino, alLand, alPort, lightGlue) = await ensureModelsLoaded() else {
            return (nil, 0, "Add DINOv2Look, ALIKEDLocal* & LightGlueALIKED .mlpackage (run tools/export_coreml_vps.py)")
        }
        let ready: LocalArea?
        do { ready = try await prepareArea(lat: lat, lon: lon) } catch { return (nil, Date().timeIntervalSince(t0) * 1000, "Map download failed — check your connection") }
        guard let area = ready, let cb = codebook else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "This area isn't mapped yet — only community-mapped streets are supported")
        }

        // 1. DINOv2-S/14 global descriptor (aspect-preserving 224x224 -> 384-d) + automatic low-light boost (<60/255)
        guard var xDino = renderRGBLetterbox(uprightImage, width: 224, height: 224, normalizeImageNet: true) else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "DINOv2 CoreML preprocess failed")
        }
        let isLowLight = xDino.meanLuma < (60.0 / 255.0)
        let imgForModel = isLowLight ? boostLowLight(uprightImage) : uprightImage
        if isLowLight, let boostedDino = renderRGBLetterbox(imgForModel, width: 224, height: 224, normalizeImageNet: true) {
            xDino = boostedDino
        }
        guard let outDino = try? await dino.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": xDino.array])),
              let dArr = outDino.featureValue(for: "descriptor")?.multiArrayValue else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "DINOv2 CoreML inference failed")
        }
        var qLook = readFloats(dArr)
        let lNorm = max(sqrt(qLook.reduce(0) { $0 + $1 * $1 }), 1e-6)
        for i in 0..<qLook.count { qLook[i] /= lNorm }

        // 2. End-to-end ALIKED-N16 with exact SDDH descriptor head (native 480x640 portrait or 640x480 landscape!)
        let isPortrait = imgForModel.extent.height > imgForModel.extent.width
        let usePort = isPortrait && alPort != nil
        let aliked = (usePort ? alPort : (alLand ?? alPort))!
        let W = usePort ? 480 : 640, H = usePort ? 640 : 480
        guard let xAl = renderRGBLetterbox(imgForModel, width: W, height: H, normalizeImageNet: false),
              let outAl = try? await aliked.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": xAl.array])),
              let kArr = outAl.featureValue(for: "keypoints")?.multiArrayValue,
              let sArr = outAl.featureValue(for: "scores")?.multiArrayValue,
              let fArr = outAl.featureValue(for: "descriptors")?.multiArrayValue else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "ALIKED CoreML inference failed")
        }
        let kVals = readFloats(kArr)
        let sVals = readFloats(sArr)
        let fVals = readFloats(fArr)
        let nKpts = sVals.count
        let fD = 128

        let minX = Double(xAl.x0 + 3), maxX = Double(xAl.x1 - 3)
        let minY = Double(xAl.y0 + 3), maxY = Double(xAl.y1 - 3)
        var qUV: [[Double]] = []
        var qDesc: [Float] = []
        qUV.reserveCapacity(nKpts)
        qDesc.reserveCapacity(nKpts * fD)
        for i in 0..<nKpts {
            if sVals[i] < 0.05 { continue }
            let px = Double(kVals[i * 2]), py = Double(kVals[i * 2 + 1])
            if px < minX || px > maxX || py < minY || py > maxY { continue }
            qUV.append([px, py])
            let base = i * fD
            var n2: Float = 0
            for c in 0..<fD { let v = fVals[base + c]; qDesc.append(v); n2 += v * v }
            let inv = 1.0 / max(sqrt(n2), 1e-6)
            let dst = qDesc.count - fD
            for c in 0..<fD { qDesc[dst + c] *= inv }
        }

        // 3. Exact isotropic focal length in letterboxed/native canvas (works identically in portrait & landscape!)
        let f = xAl.scaledW / 2.0 / tan(fovDeg * .pi / 360.0)
        let cx = Double(xAl.x0) + xAl.scaledW / 2.0
        let cy = Double(xAl.y0) + xAl.scaledH / 2.0
        let lgMatcher: (([[Float]], [Float], [[Float]], [Float]) -> [(Int, Int)])? = lightGlue.map { lg in
            { [weak self] qn, qd, mn, md in
                self?.matchLightGlue(lg, qNorm: qn, qDesc: qd, mNorm: mn, mDesc: md) ?? []
            }
        }
        let res = area.locate(
            queryLook: qLook, queryUV: qUV, queryDesc: qDesc,
            fx: f, fy: f, cx: cx, cy: cy,
            gCam: gCam, gpsLat: lat, gpsLon: lon, codebook: cb,
            imageWidth: Double(W), imageHeight: Double(H),
            gpsAccuracyM: gpsAccuracyM,
            compassYawDeg: compassYawDeg,
            vioPred: vioPred,
            vioPose: vioPose,
            timestamp: timestamp,
            rigCache: rigCache,
            pairMatcher: lgMatcher
        )
        let ms = Date().timeIntervalSince(t0) * 1000.0
        let msg = res == nil ? "Street not recognised (local)" : (res!.sure ? "Matched locally, \(res!.inliers) corners" : "Match unsure (local)")
        return (res, ms, msg)
    }
}
