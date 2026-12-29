import Foundation

// CLI harness compiled on Linux to test LocalVPSEngine.swift bit-for-bit against Python!
while let line = readLine() {
    let p = line.split(separator: " ").map(String.init)
    guard !p.isEmpty else { continue }
    switch p[0] {
    case "s2":
        let lat = Double(p[1])!, lon = Double(p[2])!, lev = Int(p[3])!
        let c = S2.cell(lat: lat, lon: lon, level: lev)
        print("\(String(c, radix: 16)) \(S2.token(c))")
    case "around":
        let lat = Double(p[1])!, lon = Double(p[2])!, m = Double(p[3])!, lev = Int(p[4])!
        print(S2.around(lat: lat, lon: lon, metres: m, level: lev).joined(separator: ","))
    case "pnp":
        // pnp <json_path> -> "ok <inliers> <tx> <ty> <tz>" or "none"
        let data = try! Data(contentsOf: URL(fileURLWithPath: p[1]))
        let obj = try! JSONSerialization.jsonObject(with: data) as! [String: Any]
        let X = (obj["X"] as! [[Double]])
        let u = (obj["u"] as! [[Double]])
        let K = (obj["K"] as! [Double])
        let g = (obj["g"] as! [Double])
        if let res = UprightPnP.solve(worldPts: X, uvPts: u, fx: K[0], fy: K[1], cx: K[2], cy: K[3], gCam: g) {
            print(String(format: "ok %d %.6f %.6f %.6f", res.inliers.count, res.tC2W[0], res.tC2W[1], res.tC2W[2]))
        } else {
            print("none")
        }
    case "parse_cbin":
        let raw = try! Data(contentsOf: URL(fileURLWithPath: p[1]))
        print(MobileCell(bytes: raw) == nil ? "rejected" : "accepted")
    case "cbin", "cbin_pair":
        // cbin <codebook.bin> <cell.cbin> <query.json>
        let cb = Codebook(bytes: try! Data(contentsOf: URL(fileURLWithPath: p[1])))!
        let cell = MobileCell(bytes: try! Data(contentsOf: URL(fileURLWithPath: p[2])))!
        let area = LocalArea(cells: [cell])!
        let qObj = try! JSONSerialization.jsonObject(with: try! Data(contentsOf: URL(fileURLWithPath: p[3]))) as! [String: Any]
        let qLook = (qObj["look"] as! [Double]).map { Float($0) }
        let qUV = qObj["uv"] as! [[Double]]
        let qDesc = (qObj["desc"] as! [Double]).map { Float($0) }
        let K = qObj["K"] as! [Double]
        let g = qObj["g"] as! [Double]
        let gpsLat = qObj["lat"] as! Double, gpsLon = qObj["lon"] as! Double
        let usePair = (p[0] == "cbin_pair")
        let matcher: (([[Float]], [Float], [[Float]], [Float]) -> [(Int, Int)])? = usePair ? { qn, qd, mn, md in
            guard qn.count == qUV.count, !mn.isEmpty else { return [] }
            // Verify normalized coords are finite & within [-1.5, 1.5], then pair by descriptor dot product
            for pt in mn where !pt[0].isFinite || !pt[1].isFinite || abs(pt[0]) > 1.51 || abs(pt[1]) > 1.51 { return [] }
            var out: [(Int, Int)] = []
            for qi in 0..<qn.count {
                var bestM = -1, bestS: Float = 0.5
                for mi in 0..<mn.count {
                    var s: Float = 0
                    for d in 0..<128 { s += qd[qi * 128 + d] * md[mi * 128 + d] }
                    if s > bestS { bestS = s; bestM = mi }
                }
                if bestM >= 0 { out.append((qi, bestM)) }
            }
            return out
        } : nil
        if let m = area.locate(queryLook: qLook, queryUV: qUV, queryDesc: qDesc, fx: K[0], fy: K[1], cx: K[2], cy: K[3], gCam: g, gpsLat: gpsLat, gpsLon: gpsLon, codebook: cb, imageWidth: K[2] * 2.0, imageHeight: K[3] * 2.0, pairMatcher: matcher) {
            print(String(format: "ok %d %.7f %.7f %.3f %.2f", m.inliers, m.lat, m.lon, m.alt, m.yawDeg))
        } else {
            print("none")
        }
    case "rig":
        // rig <json_path> -> "ok <uniq> <supFrames> <tx> <ty> <tz>" or "none"
        let obj = try! JSONSerialization.jsonObject(with: try! Data(contentsOf: URL(fileURLWithPath: p[1]))) as! [String: Any]
        let rawFrames = obj["frames"] as! [[String: Any]]
        var frames: [UprightPnP.RigFrame] = []
        for rf in rawFrames {
            let X = rf["X"] as! [[Double]]
            let u = rf["u"] as! [[Double]]
            let kp = rf["kp"] as! [Int]
            let K = rf["K"] as! [Double]
            let T = rf["T_vio"] as! [Double]
            let g = rf["g"] as! [Double]
            frames.append(UprightPnP.RigFrame(worldPts: X, uvPts: u, kpIds: kp, fx: K[0], fy: K[1], cx: K[2], cy: K[3], tC2WVio: T, gCam: g))
        }
        if let res = UprightPnP.solveMultiFrame(frames: frames, tries: 900, pxThresh: 4.0) {
            print(String(format: "ok %d %d %.6f %.6f %.6f", res.uniqueInliers, res.supportingFrames, res.pose.tC2W[0], res.pose.tC2W[1], res.pose.tC2W[2]))
        } else {
            print("none")
        }
    case "cbin_adapt":
        // cbin_adapt <codebook.bin> <cell.cbin> <query.json> (supports gps_acc, compass, vio_pred, rig_frames)
        let cb = Codebook(bytes: try! Data(contentsOf: URL(fileURLWithPath: p[1])))!
        let cell = MobileCell(bytes: try! Data(contentsOf: URL(fileURLWithPath: p[2])))!
        let area = LocalArea(cells: [cell])!
        let qObj = try! JSONSerialization.jsonObject(with: try! Data(contentsOf: URL(fileURLWithPath: p[3]))) as! [String: Any]
        let qLook = (qObj["look"] as! [Double]).map { Float($0) }
        let qUV = qObj["uv"] as! [[Double]]
        let qDesc = (qObj["desc"] as! [Double]).map { Float($0) }
        let K = qObj["K"] as! [Double]
        let g = qObj["g"] as! [Double]
        let gpsLat = qObj["lat"] as! Double, gpsLon = qObj["lon"] as! Double
        let gpsAcc = (qObj["gps_acc"] as? Double) ?? 10.0
        let compass = qObj["compass"] as? Double
        var vioPred: (lat: Double, lon: Double, yawDeg: Double)? = nil
        if let vp = qObj["vio_pred"] as? [Double], vp.count == 3 {
            vioPred = (vp[0], vp[1], vp[2])
        }
        let rig = RigCache(maxFrames: 5, maxAgeSec: 25.0)
        if let prev = qObj["rig_prev"] as? [[String: Any]] {
            for pf in prev {
                let f = UprightPnP.RigFrame(
                    worldPts: pf["X"] as! [[Double]], uvPts: pf["u"] as! [[Double]], kpIds: pf["kp"] as! [Int],
                    fx: K[0], fy: K[1], cx: K[2], cy: K[3], tC2WVio: pf["T_vio"] as! [Double], gCam: pf["g"] as! [Double]
                )
                let org = pf["origin"] as! [Double]
                rig.push(frame: f, origin: (org[0], org[1], org[2]), timestamp: (pf["t"] as? Double) ?? 1.0)
            }
        }
        let vioPose = qObj["T_vio"] as? [Double]
        let ts = (qObj["t"] as? Double) ?? 5.0
        if let m = area.locate(
            queryLook: qLook, queryUV: qUV, queryDesc: qDesc,
            fx: K[0], fy: K[1], cx: K[2], cy: K[3], gCam: g,
            gpsLat: gpsLat, gpsLon: gpsLon, codebook: cb,
            imageWidth: K[2] * 2.0, imageHeight: K[3] * 2.0,
            gpsAccuracyM: gpsAcc, compassYawDeg: compass,
            vioPred: vioPred, vioPose: vioPose, timestamp: ts,
            rigCache: vioPose != nil ? rig : nil
        ) {
            print(String(format: "ok %d %d %.7f %.7f %.3f %.2f", m.inliers, m.sure ? 1 : 0, m.lat, m.lon, m.alt, m.yawDeg))
        } else {
            print("none")
        }
    default:
        print("unknown")
    }
}
