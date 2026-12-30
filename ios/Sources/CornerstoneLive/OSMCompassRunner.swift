import CoreImage
import CoreML
import Foundation

/// On-device iOS Tier-2 fallback runner powered by Apache-2.0 Cornerstone-Compass v2:
///   1. Runs ONLY when the user's current street has no `.cbin` S2 tile (unmapped street anywhere on Earth).
///   2. Downloads Overpass OpenStreetMap JSON for the whole S2 square the phone is in, so the exact position is never sent
///      (cached locally by square, primary + fallback Overpass mirror, rate-limit backoff).
///   3. Rasterizes (area, way, node) into 128x128x3 via pure-Swift `OSMRasterizer`, runs `CompassOSM.mlpackage`
///      (cached while within 15 m of patch center) and `CompassBEV.mlpackage` on Apple Neural Engine.
///   4. Runs `CompassMatcher` 3-DoF FFT correlation + 5-frame ARKit VIO rigid fusion + calibrated Bayesian priors.
final class OSMCompassRunner {
    private let cacheDir: URL
    private let ci = CIContext()
    private let matcher = CompassMatcher(maxFrames: 8, maxAgeSec: 50.0, minStepM: 3.5, maxEvictDistM: 32.0)
    private var bevModel: MLModel?
    private var osmModel: MLModel?
    private var modelLoadTask: Task<(MLModel?, MLModel?), Never>?

    // Cached map embedding so CompassOSM + map 2D FFT runs at most once every ~15 m walked
    private var mapCenter: (lat: Double, lon: Double)?
    private var cachedTemp: Float = 33.78
    private var lastOSMData: (token: String, data: Data)?
    private var overpassBackoffUntil: Date = .distantPast
    private let turn = Turn(), restart = Guarded(false)
    private static let freshDays = 30.0  // after this a saved square is asked for again; the old one is used if that fails
    private let maxOSMBytes = 4_194_304  // 4 MB hard safety cap (a dense city-centre square is about 1 MB)

    private static let overpassEndpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]

    init() {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        // Older versions kept files centred on the exact position, which also missed part of the square: remove them.
        try? FileManager.default.removeItem(at: caches.appendingPathComponent("CornerstoneOSMCache", isDirectory: true))
        self.cacheDir = caches.appendingPathComponent("CornerstoneOSMSquares", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)

        self.modelLoadTask = Task.detached(priority: .utility) {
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
            return (load("CompassBEV"), load("CompassOSM"))
        }
    }

    var modelsAvailable: Bool {
        if bevModel != nil && osmModel != nil { return true }
        let hasB = Bundle.main.url(forResource: "CompassBEV", withExtension: "mlmodelc") != nil
            || Bundle.main.url(forResource: "CompassBEV", withExtension: "mlpackage") != nil
        let hasO = Bundle.main.url(forResource: "CompassOSM", withExtension: "mlmodelc") != nil
            || Bundle.main.url(forResource: "CompassOSM", withExtension: "mlpackage") != nil
        return hasB && hasO
    }

    /// Forget the frames of the walk so far (session start, stop, interruption). It happens before the next photo: a photo may still be using them.
    func reset() { restart.set(true) }

    private func ensureModels() async -> (MLModel, MLModel)? {
        if let b = bevModel, let o = osmModel { return (b, o) }
        if let task = modelLoadTask {
            let (b, o) = await task.value
            bevModel = b; osmModel = o; modelLoadTask = nil
        }
        guard let b = bevModel, let o = osmModel else { return nil }
        return (b, o)
    }

    /// Fetch or load cached Overpass OSM JSON for the S2 square holding `(lat, lon)`. Only the square is sent, never the position.
    private func fetchOSMJSON(lat: Double, lon: Double) async -> Data? {
        let tok = Square.at(lat, lon)
        if let mem = lastOSMData, mem.token == tok { return mem.data }

        let local = cacheDir.appendingPathComponent("\(tok).json")
        let saved = (try? Data(contentsOf: local)).flatMap { $0.count <= maxOSMBytes && OSMRequest.usable($0) ? $0 : nil }
        let age = ((try? FileManager.default.attributesOfItem(atPath: local.path))?[.modificationDate] as? Date).map { Date().timeIntervalSince($0) / 86400 } ?? .infinity
        if let saved, age < Self.freshDays {
            lastOSMData = (tok, saved)
            return saved
        }
        guard Date() >= overpassBackoffUntil else { return saved }

        guard let query = OSMRequest.query(tok),
              let bodyData = ("data=" + (query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "")).data(using: .utf8) else { return saved }

        for endpoint in Self.overpassEndpoints {
            guard let url = URL(string: endpoint) else { continue }
            var req = URLRequest(url: url, timeoutInterval: 4.5)
            req.httpMethod = "POST"
            req.httpBody = bodyData
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            req.setValue("Cornerstone-iOS/1.0 (https://github.com/kieran514/Cornerstone)", forHTTPHeaderField: "User-Agent")
            if let (data, resp) = try? await URLSession.shared.data(for: req),
               let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode), data.count <= maxOSMBytes, OSMRequest.usable(data) {
                try? data.write(to: local, options: .atomic)
                lastOSMData = (tok, data)
                return data
            }
        }
        overpassBackoffUntil = Date().addingTimeInterval(20.0)  // whatever went wrong, not again with every photo
        return saved
    }

    /// Aspect-preserving square-padded 280x280 ImageNet-normalized tensor + exact adjusted horizontal FOV in radians.
    private func renderSquare280(_ upright: CIImage, fovDeg: Double) -> (array: MLMultiArray, hfovRad: Float, meanLuma: Double)? {
        let ext = upright.extent
        let srcW = Double(ext.width), srcH = Double(ext.height)
        guard srcW > 16, srcH > 16 else { return nil }
        let side = max(srcW, srcH)
        let S = 280
        let scale = Double(S) / side
        let drawW = max(1, Int((srcW * scale).rounded()))
        let drawH = max(1, Int((srcH * scale).rounded()))
        let x0 = (S - drawW) / 2
        let y0 = (S - drawH) / 2

        let resized = upright
            .transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
            .transformed(by: CGAffineTransform(scaleX: Double(drawW) / srcW, y: Double(drawH) / srcH))
        guard let cg = ci.createCGImage(resized, from: CGRect(x: 0, y: 0, width: drawW, height: drawH)) else { return nil }

        var rgba = [UInt8](repeating: 0, count: drawW * drawH * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(data: &rgba, width: drawW, height: drawH, bitsPerComponent: 8, bytesPerRow: drawW * 4, space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: drawW, height: drawH))

        guard let arr = try? MLMultiArray(shape: [1, 3, NSNumber(value: S), NSNumber(value: S)], dataType: .float32) else { return nil }
        let dst = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let plane = S * S
        // Zero-pad border (matches F.pad(..., value=0.0) in post-ImageNet-normalized space!)
        dst.initialize(repeating: 0, count: 3 * plane)

        let mean: (Float, Float, Float) = (0.485, 0.456, 0.406)
        let invStd: (Float, Float, Float) = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)
        var lumaSum = 0.0
        for y in 0..<drawH {
            let sy = y * drawW
            let dy = (y + y0) * S + x0
            for x in 0..<drawW {
                let p = (sy + x) * 4
                let r = Float(rgba[p]) / 255.0
                let g = Float(rgba[p + 1]) / 255.0
                let b = Float(rgba[p + 2]) / 255.0
                lumaSum += 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                let o = dy + x
                dst[o] = (r - mean.0) * invStd.0
                dst[plane + o] = (g - mean.1) * invStd.1
                dst[2 * plane + o] = (b - mean.2) * invStd.2
            }
        }
        let meanLuma = lumaSum / Double(drawW * drawH)
        let tanHalf = tan(fovDeg * .pi / 360.0) * (side / srcW)
        let hfovRad = Float(2.0 * atan(tanHalf))
        return (arr, hfovRad, meanLuma)
    }

    private func readFloats(_ arr: MLMultiArray) -> [Float] {
        let count = arr.count
        var out = [Float](repeating: 0, count: count)
        let dims = arr.shape.count
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        let f32Ptr = arr.dataType == .float32 ? arr.dataPointer.assumingMemoryBound(to: Float.self) : nil
        #if arch(arm64)
        let f16Ptr = arr.dataType == .float16 ? arr.dataPointer.assumingMemoryBound(to: Float16.self) : nil
        #endif
        var coords = [Int](repeating: 0, count: dims)
        for idx in 0..<count {
            var off = 0
            for d in 0..<dims { off += coords[d] * strides[d] }
            if let p = f32Ptr { out[idx] = p[off] }
            else {
                #if arch(arm64)
                out[idx] = f16Ptr.map { Float($0[off]) } ?? arr[off].floatValue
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

    /// Run Tier-2 OSM Neural BEV localization on an unmapped street.
    func localize(
        uprightImage: CIImage,
        fovDeg: Double,
        lat: Double,
        lon: Double,
        gpsAccuracyM: Double,
        compassYawDeg: Double?,
        vio: Vio,
        timestamp: Double
    ) async -> (fix: CompassFix?, ms: Double, message: String) {
        await turn.take()
        if restart.swap(false) { matcher.reset(); mapCenter = nil }
        let answer = await look(uprightImage, fovDeg, lat, lon, gpsAccuracyM, compassYawDeg, vio, timestamp)
        await turn.give()
        return answer
    }

    private func look(
        _ uprightImage: CIImage, _ fovDeg: Double, _ lat: Double, _ lon: Double, _ gpsAccuracyM: Double, _ compassYawDeg: Double?, _ vio: Vio, _ timestamp: Double
    ) async -> (fix: CompassFix?, ms: Double, message: String) {
        let t0 = Date()
        guard let (bevM, osmM) = await ensureModels() else {
            return (nil, 0, "This area isn't mapped yet — only community-mapped streets are supported")
        }

        // 1. Render square-padded 280x280 tensor + pitch-black guard (Compass v3 handles day + lit night;
        //    real streetlamp night median luma is ~22.5/255, so < 12/255 only skips pocket / unlit pitch-black frames)
        guard let imgPrep = renderSquare280(uprightImage, fovDeg: fovDeg) else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "OSM Compass preprocess failed")
        }
        if imgPrep.meanLuma < (12.0 / 255.0) {
            return (nil, Date().timeIntervalSince(t0) * 1000, "Unmapped street (pitch black — GPS+VIO active)")
        }

        // 2. Ensure OSM map embedding is encoded & FFT-cached within 15 m of current GPS
        let needMap: Bool = {
            guard let mc = mapCenter else { return true }
            let loc = Frame0(lat: mc.lat, lon: mc.lon).local(lat, lon, 0)
            return hypot(loc.e, loc.n) > 15.0
        }()
        if needMap {
            guard let osmData = await fetchOSMJSON(lat: lat, lon: lon),
                  let raster = OSMRasterizer.rasterize(overpassJSON: osmData, centerLat: lat, centerLon: lon) else {
                return (nil, Date().timeIntervalSince(t0) * 1000, "Unmapped street (OSM map unavailable — GPS+VIO active)")
            }
            guard raster.hasEnoughContext else {
                return (nil, Date().timeIntervalSince(t0) * 1000, "Unmapped open area (no nearby OSM buildings/roads — GPS+VIO active)")
            }
            guard let osmArr = try? MLMultiArray(shape: [1, 3, 128, 128], dataType: .int32) else {
                return (nil, Date().timeIntervalSince(t0) * 1000, "OSM array alloc failed")
            }
            let ptr = osmArr.dataPointer.assumingMemoryBound(to: Int32.self)
            raster.indices.withUnsafeBufferPointer { buf in
                ptr.initialize(from: buf.baseAddress!, count: raster.indices.count)
            }
            guard let osmOut = try? await osmM.prediction(from: MLDictionaryFeatureProvider(dictionary: ["osm_idx": osmArr])),
                  let featArr = osmOut.featureValue(for: "map_feat")?.multiArrayValue else {
                return (nil, Date().timeIntervalSince(t0) * 1000, "CompassOSM CoreML inference failed")
            }
            if let tArr = osmOut.featureValue(for: "temp")?.multiArrayValue {
                let tv = readFloats(tArr).first ?? 28.88
                if tv.isFinite && tv >= 1.0 && tv <= 50.0 { cachedTemp = tv }
            }
            matcher.setMapEmbedding(readFloats(featArr), centerLat: lat, centerLon: lon)
            mapCenter = (lat, lon)
        }

        // 3. Encode current camera frame -> 64x64x24 metric BEV
        guard let fovArr = try? MLMultiArray(shape: [1], dataType: .float32) else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "FOV array alloc failed")
        }
        fovArr[0] = NSNumber(value: imgPrep.hfovRad)
        guard let bevOut = try? await bevM.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": imgPrep.array, "hfov_rad": fovArr])),
              let bevArr = bevOut.featureValue(for: "bev")?.multiArrayValue,
              let valArr = bevOut.featureValue(for: "valid")?.multiArrayValue else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "CompassBEV CoreML inference failed")
        }

        // 4. 3-DoF FFT correlation + 5-frame ARKit VIO fusion + Bayesian decode
        guard let vol = matcher.correlate(
            bev: readFloats(bevArr),
            valid: readFloats(valArr),
            temp: cachedTemp,
            compassYawDeg: compassYawDeg,
            halfConeDeg: 65.0
        ) else {
            return (nil, Date().timeIntervalSince(t0) * 1000, "OSM Compass correlation skipped")
        }

        let fix = matcher.updateAndDecode(
            volume: vol,
            vioA: vio.a, vioB: vio.b, vioYawRad: vio.yaw, timestamp: timestamp,
            gpsLat: lat, gpsLon: lon, gpsAccuracyM: gpsAccuracyM,
            compassYawDeg: compassYawDeg
        )
        let ms = Date().timeIntervalSince(t0) * 1000.0
        guard let fix else {
            return (nil, ms, "Unmapped street (low OSM visual confidence — GPS+VIO active)")
        }
        let msg = String(format: "OSM Compass lock (%d-fr, ±%.0fm, %.0f%% conf)", fix.framesFused, fix.sdPosM, fix.confidence * 100)
        return (fix, ms, msg)
    }
}
