import ARKit
import AVFoundation
import CoreLocation
import Network
import UIKit

/// The screen stays on while anything needs it: walking and sending can overlap.
@MainActor enum Awake {
    static var live = false { didSet { set() } }
    static var sending = false { didSet { set() } }
    private static func set() { UIApplication.shared.isIdleTimerDisabled = live || sending }
}

func upright(_ T: simd_float4x4) -> Turned { Turned(x: T.columns.0.y, y: T.columns.1.y) }

/// Records a street for mapping: the video, and beside it ARKit's movement and lens and the GPS, all on the video's clock. Read by tools/phone_recording.py.
/// Everything is written as it comes in, so a crash or an empty battery costs at most the last seconds.
final class Recorder {
    let folder: URL
    private(set) var seconds = 0.0, metres = 0.0
    private let queue = DispatchQueue(label: "recorder"), wall: Double
    private var writer: AVAssetWriter?, input: AVAssetWriterInput?, adaptor: AVAssetWriterInputPixelBufferAdaptor?, frames: FileHandle, gps: FileHandle, first: Double?, last = -1.0, spot: simd_float3?, waiting = 0, shape = (w: 0, h: 0, sideways: false, start: 0.0), early: [CLLocation] = [], pendingTurn: Turned? = nil, steadyFrames = 0
    private(set) var lockedTurn: Turned? = nil
    private(set) var failure: String?

    init() throws {
        folder = Recordings.home.appendingPathComponent(Files.name(Date()))
        let dir = folder; try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true); wall = Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime  // ARKit counts from the phone's start, GPS from 1970
        func open(_ n: String, _ head: String) throws -> FileHandle { let u = dir.appendingPathComponent(n); try Data((head + "\n").utf8).write(to: u); let h = try FileHandle(forWritingTo: u); try h.seekToEnd(); return h }
        frames = try open("frames.csv", Files.frames); gps = try open("gps.csv", Files.gps)
    }

    /// Call with every ARKit frame, on the main thread; about 30 a second are kept.
    func add(_ frame: ARFrame) {
        guard failure == nil, frame.timestamp - last > 0.03, waiting < 4 else { return }  // ARKit stops if too many of its pictures are held back
        let T = frame.camera.transform, K = frame.camera.intrinsics, picture = frame.capturedImage, good: Bool = { if case .normal = frame.camera.trackingState { return true }; return false }()
        if first == nil {
            guard abs(T.columns.2.y) < 0.7 else { steadyFrames = 0; return }
            let nowTurn = upright(T)
            if pendingTurn == nowTurn { steadyFrames += 1 } else { pendingTurn = nowTurn; steadyFrames = 1 }
            guard steadyFrames >= 10 else { return }
            first = frame.timestamp; begin(frame)
        }
        guard failure == nil else { return }
        last = frame.timestamp; seconds = frame.timestamp - first!; let t = seconds, p = simd_make_float3(T.columns.3), q = simd_quatf(T); if let s = spot { if simd_distance(s, p) > 0.3 { metres += Double(simd_distance(s, p)); spot = p } } else { spot = p }
        let row = Files.frame(t: t, p: [p.x, p.y, p.z], q: [q.imag.x, q.imag.y, q.imag.z, q.real], fx: K.columns.0.x, fy: K.columns.1.y, good: good)
        waiting += 1
        queue.async { [self] in
            var said: String?
            if input?.isReadyForMoreMediaData == true { if adaptor?.append(picture, withPresentationTime: CMTime(seconds: t, preferredTimescale: 90_000)) == true { do { try frames.write(contentsOf: Data(row.utf8)) } catch { said = error.localizedDescription } } else { said = writer?.error?.localizedDescription ?? "the video could not be written" } }
            DispatchQueue.main.async { self.waiting -= 1; if let said { self.failure = said } }
        }
    }

    func add(_ l: CLLocation) {
        guard let first else { early.append(l); return }
        let row = Files.fix(t: l.timestamp.timeIntervalSince1970 - wall - first, lat: l.coordinate.latitude, lon: l.coordinate.longitude, alt: l.altitude, accuracy: l.horizontalAccuracy, vertical: l.verticalAccuracy, speed: l.speed, course: l.course)
        queue.async { [self] in try? gps.write(contentsOf: Data(row.utf8)) }
    }

    private func begin(_ frame: ARFrame) {
        let s = frame.camera.imageResolution, turned = upright(frame.camera.transform), w = Int(s.width), h = Int(s.height)
        lockedTurn = turned
        do {
            let a = try AVAssetWriter(outputURL: folder.appendingPathComponent("video.mov"), fileType: .mov); a.movieFragmentInterval = CMTime(seconds: 5, preferredTimescale: 600)
            let i = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: w, AVVideoHeightKey: h, AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 12_000_000, AVVideoExpectedSourceFrameRateKey: 30, AVVideoMaxKeyFrameIntervalDurationKey: 1]])
            i.expectsMediaDataInRealTime = true; i.transform = CGAffineTransform(rotationAngle: turned.angle)
            adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: i, sourcePixelBufferAttributes: nil); guard a.canAdd(i) else { throw CocoaError(.fileWriteUnknown) }; a.add(i)
            guard a.startWriting() else { throw a.error ?? CocoaError(.fileWriteUnknown) }; a.startSession(atSourceTime: .zero); writer = a; input = i
        } catch { failure = error.localizedDescription }
        shape = (w, h, turned.sideways, wall + frame.timestamp); let wait = early; early = []; wait.forEach(add)
    }

    /// info.json is written last: a folder without it was cut short, and is repaired by Recordings.repair().
    func finish(_ done: @escaping () -> Void) {
        let end = { [self] in try? frames.close(); try? gps.close(); if first != nil, let d = Files.info(width: shape.w, height: shape.h, sideways: shape.sideways, seconds: seconds, metres: metres, start: shape.start, repaired: false) { try? d.write(to: folder.appendingPathComponent("info.json"), options: .atomic) } else { try? FileManager.default.removeItem(at: folder) }; DispatchQueue.main.async(execute: done) }
        queue.async { [self] in guard let writer, writer.status == .writing else { end(); return }; input?.markAsFinished(); writer.finishWriting { end() } }
    }

    static func advice(_ frame: ARFrame, turning: Double, gps: CLLocation?, lockedTurn: Turned? = nil) -> String? {
        let k: Advice.Tracking = { if case .limited(let why) = frame.camera.trackingState { return why == .excessiveMotion ? .tooFast : why == .insufficientFeatures ? .tooPlain : .other }; return .fine }()
        let rotated = lockedTurn != nil && abs(frame.camera.transform.columns.2.y) < 0.7 && upright(frame.camera.transform) != lockedTurn
        return Advice.now(tracking: k, light: frame.lightEstimate.map { Double($0.ambientIntensity) }, turning: turning, tilt: Double(frame.camera.transform.columns.2.y), hot: ProcessInfo.processInfo.thermalState == .critical, gps: gps != nil, rotated: rotated)
    }
}

/// The recordings on this phone, and sending them to the PC. A broken connection carries on where it stopped.
@MainActor final class Recordings: ObservableObject {
    struct Item: Identifiable { let id: String, folder: URL, minutes: Double, metres: Double, bytes: Int64, sent: Bool }
    @Published var items: [Item] = []
    @Published var sending: String?
    @Published var share = 0.0
    @Published var problem = ""
    private var job: Task<Void, Never>?
    nonisolated static let home = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    private static let piece = 8_000_000
    @Published private(set) var wifi = false
    var recording = false { didSet { next() } }
    var server = "" { didSet { next() } }
    var automatic = true { didSet { next() } }
    private let watch = NWPathMonitor(requiredInterfaceType: .wifi)  // asks for Wi-Fi itself, because Tailscale hides what is underneath

    init() {
        watch.pathUpdateHandler = { [weak self] p in let ok = p.status == .satisfied, dear = p.isExpensive, low = p.isConstrained; Task { @MainActor in guard let self else { return }; self.wifi = Sending.allowed(wifi: ok, expensive: dear, constrained: low, recording: false); if self.wifi { self.next() } else { self.job?.cancel() } } }
        watch.start(queue: DispatchQueue(label: "wifi"))
    }

    /// Sends what is still waiting, oldest first, as long as Wi-Fi is there and nothing is being filmed.
    func next() { if recording { job?.cancel(); return }; guard automatic, wifi, !server.isEmpty, sending == nil, !paused, let i = items.last(where: { !$0.sent }) else { return }; send(i) }
    private var paused = false

    nonisolated static var freeGB: Double { let v = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]); return Double(v?.volumeAvailableCapacityForImportantUsage ?? 0) / 1e9 }
    nonisolated static func size(_ u: URL) -> Int64 { ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? NSNumber)?.int64Value ?? 0 }

    func refresh() {
        let all = (try? FileManager.default.contentsOfDirectory(at: Self.home, includingPropertiesForKeys: nil)) ?? []
        items = all.filter { $0.lastPathComponent.hasPrefix("street-") }.sorted { $0.lastPathComponent > $1.lastPathComponent }.compactMap { f in
            guard let d = try? Data(contentsOf: f.appendingPathComponent("info.json")), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
            return Item(id: f.lastPathComponent, folder: f, minutes: (j["seconds"] as? Double ?? 0) / 60, metres: j["metres"] as? Double ?? 0, bytes: Files.all.reduce(0) { $0 + Self.size(f.appendingPathComponent($1)) }, sent: FileManager.default.fileExists(atPath: f.appendingPathComponent("sent").path)) }
    }

    /// After a crash: the video is playable up to its last seconds, so give the folder the info.json it lacks. Only when nothing is being recorded.
    func repair() async {
        guard !recording else { return }
        for f in (try? FileManager.default.contentsOfDirectory(at: Self.home, includingPropertiesForKeys: nil)) ?? [] where f.lastPathComponent.hasPrefix("street-") && !FileManager.default.fileExists(atPath: f.appendingPathComponent("info.json").path) {
            let a = AVURLAsset(url: f.appendingPathComponent("video.mov")); guard let v = try? await a.loadTracks(withMediaType: .video).first, let s = try? await v.load(.naturalSize), let t = try? await v.load(.preferredTransform), let d = try? await a.load(.duration) else { continue }
            if let b = Files.info(width: Int(s.width), height: Int(s.height), sideways: abs(t.b) > 0.5, seconds: d.seconds, metres: 0, start: nil, repaired: true) { try? b.write(to: f.appendingPathComponent("info.json"), options: .atomic) }
        }
        refresh(); next()
    }

    func delete(_ i: Item) { guard sending != i.id else { return }; try? FileManager.default.removeItem(at: i.folder); refresh() }
    func pause() { paused = true; job?.cancel() }
    func resume(_ i: Item) { paused = false; send(i) }

    private func send(_ i: Item) {
        guard sending == nil, wifi, !recording else { return }
        sending = i.id; share = 0; problem = ""; Awake.sending = true
        job = Task {
            do { try await push(i, server); try Data().write(to: i.folder.appendingPathComponent("sent")) }
            catch is CancellationError {} catch let e as URLError where e.code == .cancelled {} catch { paused = true; problem = "Stopped: \(error.localizedDescription) Tap Send to try again." }
            sending = nil; Awake.sending = false; refresh(); next()
        }
    }

    private static func wifiOnly(_ u: URL, _ wait: Double) -> URLRequest { var q = URLRequest(url: u, timeoutInterval: wait); q.allowsCellularAccess = false; q.allowsExpensiveNetworkAccess = false; q.allowsConstrainedNetworkAccess = false; return q }
    private struct Size: Decodable { var size: Int64? }
    private struct Refused: LocalizedError { let errorDescription: String? }

    private func push(_ i: Item, _ server: String) async throws {
        var before: Int64 = 0
        for n in Files.all {
            let file = i.folder.appendingPathComponent(n), all = Self.size(file); guard let u = URL(string: "\(server)/recordings/\(i.id)/\(n)") else { throw Refused(errorDescription: "The PC's address is not valid.") }
            let (d, r) = try await URLSession.shared.data(for: Self.wifiOnly(u, 10)); guard (r as? HTTPURLResponse)?.statusCode == 200, var at = try JSONDecoder().decode(Size.self, from: d).size else { throw Refused(errorDescription: "The PC did not accept the recording.") }
            if Sending.next(has: at, of: all) == .clash { throw Refused(errorDescription: "The PC has another recording with this name.") }
            let h = try FileHandle(forReadingFrom: file); defer { try? h.close() }
            var tries = 0
            while at < all {
                try Task.checkCancellation(); try h.seek(toOffset: UInt64(at)); guard let b = try h.read(upToCount: Self.piece), !b.isEmpty else { throw Refused(errorDescription: "The recording could not be read.") }
                var q = Self.wifiOnly(u, 60); q.httpMethod = "PUT"; q.setValue("\(at)", forHTTPHeaderField: "X-Offset")
                do {
                    let (d, r) = try await URLSession.shared.upload(for: q, from: b), c = (r as? HTTPURLResponse)?.statusCode, now = try? JSONDecoder().decode(Size.self, from: d).size
                    guard c == 200 || c == 409, let now, now <= all else { throw Refused(errorDescription: c == 507 ? "The PC's disk is nearly full." : "The PC did not accept the recording.") }
                    at = now; tries = 0
                } catch let e as URLError where e.code != .cancelled && tries < 5 { tries += 1; try await Task.sleep(for: .seconds(2 * tries)) }  // the 409 answer then says how much arrived
                share = Double(before + at) / Double(max(i.bytes, 1))
            }
            before += all
        }
    }
}
