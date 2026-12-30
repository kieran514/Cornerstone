import Foundation

// Compiled Linux Swift test harness for OSMCompassEngine.swift + Fusion.swift.
// Reads commands on stdin and emits machine-parseable results on stdout for pytest verification.
// Commands:
//   RASTER <json_path> <centerLat> <centerLon> <out_bin_path>
//   QUERY <lat> <lon>
//   RASTER_RAW <base64_json> <centerLat> <centerLon>
//   CORR <map_f32_bin> <bev_f32_bin> <val_f32_bin> <temp> <compass_deg_or_nan> <half_cone> <out_f32_bin>
//   DECODE <scores_f32_bin> <temp> <lat> <lon> <gpsE> <gpsN> <gpsSig> <compass_deg_or_nan> <n_frames>
//   FUSE5 <case_json_path>

func readF32(_ path: String) -> [Float] {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return [] }
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

func writeF32(_ vals: [Float], to path: String) {
    vals.withUnsafeBufferPointer { buf in
        let data = Data(buffer: buf)
        try? data.write(to: URL(fileURLWithPath: path))
    }
}

func writeI32(_ vals: [Int32], to path: String) {
    vals.withUnsafeBufferPointer { buf in
        let data = Data(buffer: buf)
        try? data.write(to: URL(fileURLWithPath: path))
    }
}

while let line = readLine() {
    let q = line.split(separator: " ").map(String.init)
    guard !q.isEmpty else { continue }
    switch q[0] {
    case "RASTER":
        let path = q[1], lat = Double(q[2])!, lon = Double(q[3])!, outPath = q[4]
        if let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
           let r = OSMRasterizer.rasterize(overpassJSON: data, centerLat: lat, centerLon: lon) {
            writeI32(r.indices, to: outPath)
            print("OK \(r.areaPixels) \(r.wayPixels) \(r.nodePixels) \(r.hasEnoughContext)")
        } else {
            print("NIL")
        }

    case "QUERY":
        let tok = Square.at(Double(q[1])!, Double(q[2])!)
        print("\(tok) \(OSMRequest.query(tok) ?? "NIL")")

    case "USABLE":
        print(OSMRequest.usable(Data(base64Encoded: q.count > 1 ? q[1] : "") ?? Data()))

    case "RASTER_RAW":
        let data = Data(base64Encoded: q[1]) ?? Data()
        let lat = Double(q[2])!, lon = Double(q[3])!
        if let r = OSMRasterizer.rasterize(overpassJSON: data, centerLat: lat, centerLon: lon) {
            print("OK \(r.areaPixels) \(r.wayPixels) \(r.nodePixels) \(r.hasEnoughContext) \(r.indices[64 * 128 + 64])")
        } else {
            print("NIL")
        }

    case "CORR":
        let mapF = readF32(q[1]), bevF = readF32(q[2]), valF = readF32(q[3])
        let temp = Float(q[4])!
        let comp: Double? = q[5] == "nan" ? nil : Double(q[5])
        let cone = Double(q[6])!
        let outPath = q[7]
        let m = CompassMatcher()
        m.setMapEmbedding(mapF, centerLat: 51.51, centerLon: -0.09)
        if let vol = m.correlate(bev: bevF, valid: valF, temp: temp, compassYawDeg: comp, halfConeDeg: cone) {
            writeF32(vol.scores, to: outPath)
            print("OK \(vol.activeBins.count)")
        } else {
            print("NIL")
        }

    case "DECODE":
        let scores = readF32(q[1])
        let temp = Float(q[2])!, lat = Double(q[3])!, lon = Double(q[4])!
        let gpsE = Double(q[5])!, gpsN = Double(q[6])!, gpsSig = Double(q[7])!
        let comp: Double? = q[8] == "nan" ? nil : Double(q[8])
        let nFr = Int(q[9])!
        if let fix = CompassMatcher.decodeBayesian(
            scores: scores, activeBins: Array(0..<64), temp: temp,
            centerLat: lat, centerLon: lon,
            gpsEastM: gpsE, gpsNorthM: gpsN, gpsSigmaM: gpsSig,
            compassYawDeg: comp, compassSigmaDeg: 35.0, framesFused: nFr
        ) {
            print("FIX \(fix.lat) \(fix.lon) \(fix.yawDeg) \(fix.sdPosM) \(fix.sdYawDeg) \(fix.confidence) \(fix.shiftFromGPSM) \(fix.varE) \(fix.covEN) \(fix.varN)")
        } else {
            print("NIL")
        }

    case "FUSE5":
        // Synthetic 5-frame L-turn VIO fusion test: each frame has an elongated straight-line ridge;
        // only the 5-frame L-turn intersection uniquely pins (E, N, yaw)!
        let m = CompassMatcher(maxFrames: 5, maxAgeSec: 30.0, minStepM: 2.0)
        let lat0 = 52.4862, lon0 = -1.8904
        let R = 64, H = 64
        // True camera positions along L-turn: North 0, 4, 8 m (yaw=0 deg), then turn East 90 deg at (0,8)->(4,8)->(8,8)
        // True frame-0 pose relative to noisy GPS (0,0) is at (E=+6m, N=-4m)
        let truePoses: [(e: Double, n: Double, yawDeg: Double, va: Double, vb: Double, vyaw: Double, t: Double)] = [
            (6.0, -4.0, 0.0,  0.0, 0.0, 0.0, 1.0),
            (6.0,  0.0, 0.0,  0.0, 4.0, 0.0, 4.0),
            (6.0,  4.0, 0.0,  0.0, 8.0, 0.0, 7.0),
            (10.0, 4.0, 90.0, 4.0, 8.0, .pi / 2, 10.0),
            (14.0, 4.0, 90.0, 8.0, 8.0, .pi / 2, 13.0),
        ]
        var lastFix: CompassFix? = nil
        for p in truePoses {
            var scores = [Float](repeating: 0.0, count: R * H * H)
            let targetR = Int((p.yawDeg / (360.0 / Double(R))).rounded()) % R
            // Put a straight-road ridge (tight laterally +-1.5 m, completely ambiguous longitudinally along road!)
            for dr in -2...2 {
                let rr = (targetR + dr + R) % R
                let rw = exp(-Double(dr * dr) / 1.5)
                for y in 0..<H {
                    let north = 31.5 - Double(y)
                    for x in 0..<H {
                        let east = Double(x) - 31.5
                        // Lateral error perpendicular to heading: for yaw=0 -> |east - p.e|; for yaw=90 -> |north - p.n|
                        let latErr = p.yawDeg < 45 ? abs(east - p.e) : abs(north - p.n)
                        scores[rr * H * H + y * H + x] = Float(rw * exp(-(latErr * latErr) / 2.5))
                    }
                }
            }
            let vol = CompassVolume(scores: scores, activeBins: Array(0..<R), centerLat: lat0, centerLon: lon0, temp: 28.88)
            lastFix = m.updateAndDecode(
                volume: vol, vioA: p.va, vioB: p.vb, vioYawRad: p.vyaw, timestamp: p.t,
                gpsLat: lat0, gpsLon: lon0, gpsAccuracyM: 12.0, compassYawDeg: p.yawDeg + 15.0
            )
        }
        if let fix = lastFix {
            let loc = Frame0(lat: lat0, lon: lon0).local(fix.lat, fix.lon, 0)
            // Anchor is frame 4: true (E=14.0, N=4.0, yaw=90.0)
            print("FUSE5_OK \(loc.e) \(loc.n) \(fix.yawDeg) \(fix.framesFused) \(fix.confidence)")
        } else {
            print("FUSE5_NIL")
        }

    default:
        print("UNKNOWN")
    }
}
