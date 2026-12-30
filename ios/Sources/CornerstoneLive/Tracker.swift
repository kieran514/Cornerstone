import ARKit
import AVFoundation
import CoreImage
import CoreLocation
import ImageIO
import SwiftUI

extension Notification.Name { static let recorded = Notification.Name("recorded") }

/// Runs the camera, VIO and GPS, sends one photo a second to the server, and keeps the joined position up to date.
final class Tracker: NSObject, ObservableObject, ARSessionDelegate, CLLocationManagerDelegate {
    @Published var here: CLLocationCoordinate2D?
    @Published var gps: CLLocation?
    @Published var heading = 0.0
    @Published var error = 0.0
    @Published var source = "Press Start"
    @Published var note = ""
    @Published var path: [CLLocationCoordinate2D] = []
    @Published var gpsPath: [CLLocationCoordinate2D] = []
    @Published var on = false
    @Published var sure = 0
    @Published var asked = 0
    @Published var corners = 0
    @Published var gpsOff: Double?  // metres between GPS and us, when locked on
    @Published var marks: [SIMD3<Float>] = []  // the corners of the last photo, in ARKit's world, so they stay on the buildings
    @Published var smooth = true  // VIO is tracking normally
    @Published var spots: [LocalVPSRunner.Spot] = []  // keystones of the squares around
    @Published var trouble = ""  // a key of ios/strings.json: what the player can do about it
    private(set) var tally = Tally()

    @Published var recorder: Recorder?  // set while a street is being recorded
    @Published var recorded = (seconds: 0.0, metres: 0.0)
    @Published var advice: String?
    let session = ARSession()
    private let location = CLLocationManager(), fusion = Fusion(), ci = CIContext(), work = DispatchQueue(label: "photo", qos: .userInitiated)
    private var localVPS: LocalVPSRunner?
    private var osmCompass: OSMCompassRunner?
    private var pose: Vio?, lastSentPose: Vio?, gpsRelaxed = false, busy = false, began = 0.0, newest = 0.0, lastPhoto = 0.0, lastDrawn = 0.0, name = "", server = "", keep = true, run = 0, turning = 0.0, before: (t: Double, yaw: Double)?
    private var compassYaw: Double?, compassAt: Double = 0.0
    private var sharpHistory: [(t: Double, score: Double)] = [], lastSharpSample: Double = 0.0, luckyDeadline: Double? = nil

    override init() { super.init(); session.delegate = self; location.delegate = self; location.desiredAccuracy = kCLLocationAccuracyBestForNavigation; location.distanceFilter = kCLDistanceFilterNone }

    func start(server: String, keep: Bool, localCDN: Bool = false) {
        guard ARWorldTrackingConfiguration.isSupported else { note = "This iPhone cannot run ARKit"; return }
        if AVCaptureDevice.authorizationStatus(for: .video) == .denied { note = "Camera access denied — enable Camera for Cornerstone in Settings"; return }
        if localCDN {
            guard !server.isEmpty, let runner = LocalVPSRunner(cdnURLString: server) else { note = "Enter your static map host URL (e.g. https://tiles.kieransaunders.com)"; return }
            self.localVPS = runner
            if self.osmCompass == nil { self.osmCompass = OSMCompassRunner() }
            begin(server, false)
            if !runner.modelsReady { note = "Add CoreML models (run tools/export_coreml_vps.py) — GPS+VIO active" }
        } else {
            self.localVPS = nil
            self.osmCompass = nil
            guard !server.isEmpty, URL(string: server + "/locate")?.host != nil else { note = "The server address is not valid"; return }
            begin(server, keep)
        }
    }

    /// Record a street for mapping. Works without any connection.
    func record() {
        guard ARWorldTrackingConfiguration.isSupported else { note = "This iPhone cannot run ARKit"; return }
        if AVCaptureDevice.authorizationStatus(for: .video) == .denied { note = "Camera access denied — enable Camera for Cornerstone in Settings"; return }
        guard Recordings.freeGB > 3 else { note = "Less than 3 GB free on this iPhone"; return }
        self.localVPS = nil
        do { let r = try Recorder(); begin("", false); recorded = (0, 0); advice = nil; recorder = r } catch { note = "Recording: " + error.localizedDescription }
    }

    private func begin(_ server: String, _ keep: Bool) {
        self.server = server; self.keep = keep; before = nil; turning = 0; let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd-HH-mm-ss"; name = "app-" + f.string(from: Date())
        path = []; gpsPath = []; marks = []; spots = []; trouble = ""; tally = Tally(); corners = 0; gpsOff = nil; sure = 0; asked = 0; busy = false; pose = nil; lastSentPose = nil; gpsRelaxed = false; run += 1; fusion.clear()
        compassYaw = nil; compassAt = 0; sharpHistory.removeAll(); lastSharpSample = 0; luckyDeadline = nil; localVPS?.resetRigCache(); osmCompass?.reset()
        location.desiredAccuracy = kCLLocationAccuracyBestForNavigation; location.distanceFilter = kCLDistanceFilterNone
        location.requestWhenInUseAuthorization(); location.startUpdatingLocation(); if CLLocationManager.headingAvailable() { location.startUpdatingHeading() }; awake(true)
        let c = ARWorldTrackingConfiguration(); c.worldAlignment = .gravity; c.planeDetection = []; if let f = ARWorldTrackingConfiguration.supportedVideoFormats.filter({ $0.imageResolution.width == 1920 && $0.imageResolution.height == 1440 }).min(by: { $0.framesPerSecond < $1.framesPerSecond }) { c.videoFormat = f }  // 4:3 uses the full sensor height (~15-20% wider portrait FOV in both live and recording modes)
        session.run(c, options: [.resetTracking, .removeExistingAnchors]); began = ProcessInfo.processInfo.systemUptime; on = true; note = "Walk on, the camera facing along the street"
    }

    func stop() { on = false; session.pause(); location.stopUpdatingLocation(); location.stopUpdatingHeading(); localVPS?.resetRigCache(); osmCompass?.reset(); luckyDeadline = nil; awake(false); source = "Stopped"; if let r = recorder { recorder = nil; note = r.failure.map { "Recording stopped: " + $0 } ?? ""; r.finish { NotificationCenter.default.post(name: .recorded, object: nil) } } }

    private func awake(_ yes: Bool) { DispatchQueue.main.async { Awake.live = yes } }

    // VIO: 60 times a second
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard on, frame.timestamp > began else { return }  // the last picture of the session before can still arrive
        newest = frame.timestamp
        switch frame.camera.trackingState { case .normal: smooth = true; case .limited(let why): smooth = why == .excessiveMotion || why == .insufficientFeatures ? false : smooth; if why == .initializing { return }; case .notAvailable: smooth = false; return }
        let T = frame.camera.transform, z = T.columns.2, p = T.columns.3, v = Vio(a: Double(p.x), b: Double(-p.z), up: Double(p.y), yaw: atan2(Double(-z.x), Double(z.z)))
        pose = v; fusion.moved(v, t: frame.timestamp)
        if let r = recorder {
            r.add(frame)
            if let b = before, frame.timestamp - b.t > 0.2 { let d = v.yaw - b.yaw; turning = abs(atan2(sin(d), cos(d))) * 180 / .pi / (frame.timestamp - b.t); before = (frame.timestamp, v.yaw) } else if before == nil { before = (frame.timestamp, v.yaw) }
            if frame.timestamp - lastDrawn > 0.25 { lastDrawn = frame.timestamp; recorded = (r.seconds, r.metres); advice = Recorder.advice(frame, turning: turning, gps: gps, lockedTurn: r.lockedTurn); if r.failure != nil || (Int(r.seconds) % 10 == 0 && Recordings.freeGB < 1) { stop(); if note.isEmpty { note = "Recording stopped: this iPhone is nearly full" } } }
            return
        }
        if frame.timestamp - lastDrawn > 0.5 { lastDrawn = frame.timestamp; show() }  // 2 Hz UI/MapKit refresh saves ~5x map GPU draw
        let level = abs(z.y) < 0.55, sharp = smooth  // skip steep pitch > 33 deg where localization degrades
        let moved = lastSentPose.map { hypot(v.a - $0.a, v.b - $0.b) } ?? .infinity
        let locked = source.hasPrefix("VPS")
        if !busy, level, sharp, let g = gps, -g.timestamp.timeIntervalSinceNow < 30 {
            // Zero-retain Lucky Imaging: track scalar Y-plane sharpness at ~12 Hz (never retains ARFrame/CVPixelBuffer).
            // When dark, waits up to 0.35 s to fire on a sharp frame (>= 90% of recent peak) instead of a mid-step blur!
            var curLuma = 0.5
            var curSharp = 0.0
            if localVPS != nil, frame.timestamp - lastSharpSample >= 0.08 {
                lastSharpSample = frame.timestamp
                let m = LocalVPSRunner.frameSharpnessAndLuma(frame.capturedImage)
                curSharp = m.sharpness; curLuma = m.luma
                sharpHistory.append((frame.timestamp, curSharp))
                sharpHistory.removeAll { frame.timestamp - $0.t > 0.45 }
            }
            let due = Cadence.due(locked: locked, dt: frame.timestamp - lastPhoto, moved: moved)
            if due || luckyDeadline != nil {
                var fireNow = true
                if localVPS != nil, curLuma < (75.0 / 255.0) {
                    if luckyDeadline == nil { luckyDeadline = frame.timestamp + 0.35 }
                    let peak = sharpHistory.map(\.score).max() ?? 0
                    let isSharpEnough = peak <= 0 || curSharp >= peak * 0.90
                    let timedOut = frame.timestamp >= (luckyDeadline ?? 0)
                    fireNow = isSharpEnough || timedOut
                }
                if fireNow {
                    luckyDeadline = nil; lastPhoto = frame.timestamp; lastSentPose = v; busy = true; photo(frame, v, g)
                }
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) { stop(); note = "Camera: " + error.localizedDescription }  // stop() clears the note of a recording
    func sessionWasInterrupted(_ session: ARSession) { if recorder != nil { stop(); note = "Recording saved. It stopped because the app left the screen." } }  // ARKit starts from zero afterwards: better a new recording
    func sessionInterruptionEnded(_ session: ARSession) { if on { run += 1; pose = nil; lastSentPose = nil; gpsRelaxed = false; busy = false; luckyDeadline = nil; sharpHistory.removeAll(); localVPS?.resetRigCache(); osmCompass?.reset(); fusion.reset(); location.desiredAccuracy = kCLLocationAccuracyBestForNavigation; location.distanceFilter = kCLDistanceFilterNone; session.run(session.configuration!, options: [.resetTracking, .removeExistingAnchors]); began = ProcessInfo.processInfo.systemUptime } }

    private func show() {
        guard let a = fusion.now(), let o = fusion.origin else { source = Fusion.Source.none.rawValue; return }
        let w = o.world(a.p), c = CLLocationCoordinate2D(latitude: w.lat, longitude: w.lon); here = c; error = a.error; source = a.source.rawValue
        let relax = a.source == .vps
        if relax != gpsRelaxed { gpsRelaxed = relax; location.desiredAccuracy = relax ? kCLLocationAccuracyNearestTenMeters : kCLLocationAccuracyBestForNavigation; location.distanceFilter = relax ? 5 : kCLDistanceFilterNone }
        if let y = a.yaw { heading = y * 180 / .pi }
        if a.source != .gps, path.last.map({ CLLocation(latitude: $0.latitude, longitude: $0.longitude).distance(from: CLLocation(latitude: w.lat, longitude: w.lon)) > 0.5 }) ?? true { path.append(c); Trail.thin(&path) }
    }

    /// A place on the map in ARKit's world, to draw it where it stands. nil until the direction is known.
    func inWorld(lat: Double, lon: Double, up: Double) -> SIMD3<Float>? { fusion.vio(lat: lat, lon: lon, up: up).map { SIMD3(Float($0.a), Float($0.up), Float(-$0.b)) } }

    /// Exact 4x4 row-major camera-to-ARKit-world matrix for the upright OpenCV RDF photo frame (consistent with `turned.camera`).
    private static func uprightVioPose(_ T: simd_float4x4, _ turned: Turned) -> [Double] {
        let c0 = turned.camera([1, 0, 0]), c1 = turned.camera([0, 1, 0]), c2 = turned.camera([0, 0, 1])
        let w0 = T * SIMD4<Float>(c0[0], c0[1], c0[2], 0)
        let w1 = T * SIMD4<Float>(c1[0], c1[1], c1[2], 0)
        let w2 = T * SIMD4<Float>(c2[0], c2[1], c2[2], 0)
        let wt = T.columns.3
        return [
            Double(w0.x), Double(w1.x), Double(w2.x), Double(wt.x),
            Double(w0.y), Double(w1.y), Double(w2.y), Double(wt.y),
            Double(w0.z), Double(w1.z), Double(w2.z), Double(wt.z),
            0, 0, 0, 1,
        ]
    }

    // The photo is turned upright, as the map's photos are. ARKit gives it sideways when the phone is held upright.
    private func photo(_ frame: ARFrame, _ v: Vio, _ g: CLLocation) {
        let T = frame.camera.transform, turned = upright(T), side = turned.sideways
        let buffer = frame.capturedImage, K = frame.camera.intrinsics, size = frame.camera.imageResolution, across = side ? 2 * atan(Double(size.height) / 2 / Double(K.columns.1.y)) : 2 * atan(Double(size.width) / 2 / Double(K.columns.0.x))
        let fusedNow = fusion.now()
        let from: CLLocationCoordinate2D = { if let a = fusedNow, let o = fusion.origin { let w = o.world(a.p); return .init(latitude: w.lat, longitude: w.lon) }; return g.coordinate }()
        let vioPred: (lat: Double, lon: Double, yawDeg: Double)? = {
            guard let a = fusedNow, a.source == .vps, a.sinceFix < 60, let o = fusion.origin, let y = a.yaw else { return nil }
            let w = o.world(a.p)
            var deg = y * 180.0 / .pi
            if deg < 0 { deg += 360.0 }
            return (w.lat, w.lon, deg)
        }()
        let freshCompass: Double? = (Date().timeIntervalSince1970 - compassAt < 5.0) ? compassYaw : nil
        let vioPose = Self.uprightVioPose(T, turned)
        let pitch = Double(asin(max(-1, min(1, -T.columns.2.y)))) * 180 / .pi
        let roll = Double(atan2(T.columns.0.y, T.columns.1.y)) * 180 / .pi
        let upCam = turned.uprightVec([T.columns.0.y, T.columns.1.y, T.columns.2.y]).map { Double($0) }
        let mine = run
        if let local = self.localVPS {
            let uprightImg = CIImage(cvPixelBuffer: buffer).oriented(CGImagePropertyOrientation(rawValue: turned.rawValue)!)
            let fovDeg = across * 180.0 / .pi
            let gpsAcc = max(5.0, g.horizontalAccuracy)
            let gpsCoord = g.coordinate
            let ts = frame.timestamp, dark = (frame.lightEstimate?.ambientIntensity ?? 1000) < 250, square = Square.at(from.latitude, from.longitude)
            let compassFallback = self.osmCompass
            Task.detached(priority: .userInitiated) { [weak self] in
                let (res, ms, msg) = await local.localize(
                    uprightImage: uprightImg, fovDeg: fovDeg, gCam: upCam,
                    lat: from.latitude, lon: from.longitude,
                    gpsAccuracyM: gpsAcc, compassYawDeg: freshCompass,
                    vioPred: vioPred, vioPose: vioPose, timestamp: ts
                )
                // Tier-2 fallback: when Tier-1 3D VPS cannot match (unmapped street or no match),
                // run on-device Cornerstone-Compass v2 (OSM Neural BEV + 5-frame ARKit VIO) to fix GPS & heading.
                var compFix: CompassFix? = nil
                var finalMs = ms
                var finalMsg = msg
                let vpsMissed = (res == nil || !(res!.sure))
                if vpsMissed, let compassFallback, compassFallback.modelsAvailable {
                    let cOut = await compassFallback.localize(
                        uprightImage: uprightImg, fovDeg: fovDeg,
                        lat: gpsCoord.latitude, lon: gpsCoord.longitude,
                        gpsAccuracyM: gpsAcc, compassYawDeg: freshCompass,
                        vio: v, timestamp: ts
                    )
                    compFix = cOut.fix
                    finalMs += cOut.ms
                    if cOut.fix != nil || msg.hasPrefix("This area isn't mapped") {
                        finalMsg = cOut.message
                    }
                }
                let version = local.version(square), spots = local.spots
                let said = "\(finalMsg) (\(Int(finalMs)) ms on-device).", street = compFix
                await MainActor.run { [weak self] in
                    guard let self, mine == self.run, self.on else { return }
                    self.busy = false
                    let outcome = Outcome.of(found: res != nil, sure: res?.sure == true, words: msg)
                    self.tally.saw(outcome, square: square, map: version, dark: dark, ms: ms, at: ts)
                    self.trouble = outcome == .offline ? "offline" : outcome == .unmapped ? "unmapped" : ""
                    if self.spots != spots { self.spots = spots }
                    self.asked += 1
                    if let res, res.sure {
                        self.sure += 1
                        self.corners = res.inliers
                        self.fusion.sawVPS(lat: res.lat, lon: res.lon, up: res.alt, yaw: res.yawDeg, corners: res.inliers, at: v)
                    } else if let fix = street {
                        self.corners = 0
                        self.fusion.sawCompass(lat: fix.lat, lon: fix.lon, yaw: fix.yawDeg, sdPos: fix.sdPosM, sdYawDeg: fix.sdYawDeg, varE: fix.varE, covEN: fix.covEN, varN: fix.varN, at: v)
                    }
                    self.note = said
                }
            }
            return
        }
        let meta: [String: Any] = ["t": Date().timeIntervalSince1970, "gps": [g.coordinate.latitude, g.coordinate.longitude, g.horizontalAccuracy, g.timestamp.timeIntervalSince1970], "speed": g.speed, "vio": [v.a, v.b, v.up, v.yaw], "gravity": [pitch, roll], "up": upCam, "K": [Double(K.columns.0.x), Double(K.columns.1.y), Double(K.columns.2.x), Double(K.columns.2.y)], "source": source, "joined": [from.latitude, from.longitude]]
        var q = URLRequest(url: URL(string: server + "/locate")!, timeoutInterval: 6); q.httpMethod = "POST"
        let metaText = (try? JSONSerialization.data(withJSONObject: meta)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
        let headers: [String: String] = ["X-Lat": "\(from.latitude)", "X-Lon": "\(from.longitude)", "X-Accuracy": "\(max(5, g.horizontalAccuracy))", "X-Fov": "\(across * 180 / .pi)", "X-Session": name, "X-Record": keep ? "1" : "0", "X-Meta": metaText]
        for (k, s) in headers { q.setValue(s, forHTTPHeaderField: k) }
        let sent = Date()
        work.async { [weak self] in
            guard let self else { return }
            let i = CIImage(cvPixelBuffer: buffer).oriented(CGImagePropertyOrientation(rawValue: turned.rawValue)!), s = min(1, 800 / max(i.extent.width, i.extent.height)), j = i.transformed(by: CGAffineTransform(scaleX: s, y: s))
            guard let data = self.ci.jpegRepresentation(of: j, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.65]) else { DispatchQueue.main.async { self.busy = false }; return }
            URLSession.shared.uploadTask(with: q, from: data) { d, r, e in DispatchQueue.main.async { if mine == self.run { self.busy = false; self.answered(d, r, e, v, sent, T, turned) } } }.resume()
        }
    }

    private struct Reply: Decodable { var found: Bool?, sure: Bool?, corners: Int?, lat: Double?, lon: Double?, height: Double?, yaw: Double?, ms: Double?, error: String?, points: [[Float]]? }

    private func answered(_ d: Data?, _ r: URLResponse?, _ e: Error?, _ v: Vio, _ sent: Date, _ T: simd_float4x4, _ turned: Turned) {
        guard on else { return }
        guard let d, let a = try? JSONDecoder().decode(Reply.self, from: d), a.error == nil else { note = "Server: " + (e?.localizedDescription ?? "no valid answer") + ". VIO and GPS carry on."; lastPhoto = newest + 1; return }
        asked += 1; let all = Int(Date().timeIntervalSince(sent) * 1000)
        if a.sure == true, let la = a.lat, let lo = a.lon, let h = a.height, let y = a.yaw { sure += 1; fusion.sawVPS(lat: la, lon: lo, up: h, yaw: y, corners: a.corners ?? 20, at: v)
            corners = a.corners ?? 0
            marks = (a.points ?? []).filter { $0.count == 3 }.map { p in  // upright photo (right, down, forward) -> ARKit's sideways camera (right, up, back) -> world
                let c = turned.camera(p), w = T * SIMD4<Float>(c[0], c[1], c[2], 1); return [w.x, w.y, w.z] }
        }
        note = (a.sure == true ? "Photo matched, \(a.corners ?? 0) corners" : a.found == true ? "Match unsure, not used" : "Street not recognised") + ". \(all) ms, \(Int(a.ms ?? 0)) of it on the GPU."
    }

    // GPS: about once a second
    func locationManager(_ m: CLLocationManager, didUpdateLocations all: [CLLocation]) {
        guard on else { return }
        for l in all where l.horizontalAccuracy > 0 && -l.timestamp.timeIntervalSinceNow < 5 { gps = l; recorder?.add(l); gpsPath.append(l.coordinate); Trail.thin(&gpsPath); fusion.sawGPS(lat: l.coordinate.latitude, lon: l.coordinate.longitude, accuracy: l.horizontalAccuracy, at: pose)
            if let a = fusion.now(), a.source == .vps, let o = fusion.origin { let g = o.local(l.coordinate.latitude, l.coordinate.longitude, 0); gpsOff = hypot(g.e - a.p.e, g.n - a.p.n) } else { gpsOff = nil }
            // Fast <0.1 ms manifest check on every GPS tick so "Not mapped" appears within ~1 s of leaving a mapped street
            if let local = self.localVPS, let mapped = local.isLocationMapped(lat: l.coordinate.latitude, lon: l.coordinate.longitude, radiusM: 35.0) {
                if !mapped {
                    if self.osmCompass?.modelsAvailable == true {
                        if !note.hasPrefix("OSM Compass") {
                            note = "Unmapped street — OSM neural compass active"
                        }
                    } else {
                        note = "This area isn't mapped yet — only community-mapped streets are supported"
                    }
                } else if note.hasPrefix("This area isn't mapped") || note.hasPrefix("Unmapped street") {
                    note = "Walk on, the camera facing along the street"
                }
            }
        }
    }
    func locationManager(_ m: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        guard on, newHeading.headingAccuracy > 0, newHeading.headingAccuracy < 35 else { return }
        let h = newHeading.trueHeading >= 0 ? newHeading.trueHeading : newHeading.magneticHeading
        if h >= 0 { compassYaw = h; compassAt = Date().timeIntervalSince1970 }
    }
    func locationManager(_ m: CLLocationManager, didFailWithError error: Error) { if m.authorizationStatus == .notDetermined || (error as? CLError)?.code == .locationUnknown { return }; note = (error as? CLError)?.code == .denied ? "Allow location for Cornerstone in Settings" : "GPS: " + error.localizedDescription }  // asked before "Allow" was tapped, or no fix yet: it goes on by itself
    func locationManagerDidChangeAuthorization(_ m: CLLocationManager) { if m.authorizationStatus == .denied { note = "Allow location for Cornerstone in Settings" } else if on { m.startUpdatingLocation(); if CLLocationManager.headingAvailable() { m.startUpdatingHeading() } } }
}
