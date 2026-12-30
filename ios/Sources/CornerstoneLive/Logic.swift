import Foundation

// Decisions and file formats of the app without any Apple framework, so they are tested on Linux (tests/test_swift_app.py).

/// How the camera's sideways picture must be turned to stand upright. Same numbers as CGImagePropertyOrientation.
enum Turned: UInt32 { case up = 1, down = 3, right = 6, left = 8
    /// x, y: how far the picture's right and top edges point up in the world.
    init(x: Float, y: Float) { self = abs(y) >= abs(x) ? (y > 0 ? .up : .down) : (x < 0 ? .right : .left) }
    var sideways: Bool { self == .right || self == .left }
    var angle: Double { switch self { case .up: return 0; case .down: return .pi; case .right: return .pi / 2; case .left: return -.pi / 2 } }  // for the video file
    /// A corner in the upright photo (right, down, forward) in ARKit's camera (right, up, back).
    func camera(_ p: [Float]) -> [Float] { switch self { case .up: return [p[0], -p[1], -p[2]]; case .down: return [-p[0], p[1], -p[2]]; case .right: return [p[1], p[0], -p[2]]; case .left: return [-p[1], -p[0], -p[2]] } }
    /// Inverse of camera(): an ARKit camera vector (right, up, back) in the upright photo (right, down, forward).
    func uprightVec(_ a: [Float]) -> [Float] { switch self { case .up: return [a[0], -a[1], -a[2]]; case .down: return [-a[0], a[1], -a[2]]; case .right: return [a[1], a[0], -a[2]]; case .left: return [-a[1], -a[0], -a[2]] } }
}

enum Files {  // checked against tools/schemas.py
    static let frames = "t,x,y,z,qx,qy,qz,qw,fx,fy,good", gps = "t,lat,lon,alt,accuracy,vertical_accuracy,speed,course", all = ["video.mov", "frames.csv", "gps.csv", "info.json"]  // info.json last: with it the PC knows the rest is there
    private static let plain = Locale(identifier: "en_US_POSIX")  // never a decimal comma
    static func frame(t: Double, p: [Float], q: [Float], fx: Float, fy: Float, good: Bool) -> String { String(format: "%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.2f,%.2f,%d\n", locale: plain, t, Double(p[0]), Double(p[1]), Double(p[2]), Double(q[0]), Double(q[1]), Double(q[2]), Double(q[3]), Double(fx), Double(fy), good ? 1 : 0) }
    static func fix(t: Double, lat: Double, lon: Double, alt: Double, accuracy: Double, vertical: Double, speed: Double, course: Double) -> String { String(format: "%.3f,%.8f,%.8f,%.2f,%.2f,%.2f,%.2f,%.1f\n", locale: plain, t, lat, lon, alt, accuracy, vertical, speed, course) }
    static func info(width: Int, height: Int, sideways: Bool, seconds: Double, metres: Double, start: Double?, repaired: Bool) -> Data? { var j: [String: Any] = ["version": 1, "width": width, "height": height, "sideways": sideways, "seconds": seconds, "metres": metres]; if let start { j["start"] = start }; if repaired { j["repaired"] = true }; return try? JSONSerialization.data(withJSONObject: j, options: .sortedKeys) }
    static func name(_ d: Date, _ zone: TimeZone = .current) -> String { let f = DateFormatter(); f.locale = plain; f.timeZone = zone; f.dateFormat = "yyyy-MM-dd-HH-mm-ss"; return "street-" + f.string(from: d) }
}

enum Trail {
    /// Long lines make the phone's map slow: from 2,000 points on, every second older one goes. The ends stay.
    static func thin<T>(_ p: inout [T]) { if p.count > 2000 { let n = p.count; p = p.enumerated().filter { $0.offset % 2 == 0 || $0.offset > n - 100 }.map(\.element) } }
}

enum Sending {
    /// Recordings are large: only over Wi-Fi, never over mobile data, a phone's hotspot (expensive) or Low Data Mode (constrained), and not while filming.
    static func allowed(wifi: Bool, expensive: Bool, constrained: Bool, recording: Bool) -> Bool { wifi && !expensive && !constrained && !recording }
    enum Next: Equatable { case go(Int64), done, clash }
    /// The PC says how much of the file it has: carry on there. More than the file holds is some other recording.
    static func next(has: Int64, of all: Int64) -> Next { has == all ? .done : has < all && has >= 0 ? .go(has) : .clash }
}

enum Advice {
    enum Tracking { case fine, tooFast, tooPlain, other }
    /// What to change right now, most important first. light: ARKit's estimate, about 1000 in a well lit place; tilt: 0 level, 1 straight down or up.
    static func now(tracking: Tracking, light: Double?, turning: Double, tilt: Double, hot: Bool, gps: Bool, rotated: Bool = false) -> String? {
        if rotated { return "Turn the phone back - keep the same way up while recording." }
        if tracking == .tooFast { return "Too fast. Move more slowly." }
        if tracking == .tooPlain { return "Not enough to see. Point along the street." }
        if let light, light < 100 { return "Too dark to map well." }
        if turning > 60 { return "Turn more slowly." }
        if abs(tilt) > 0.5 { return "Point the camera along the street." }
        if hot { return "The phone is very hot. Stop soon." }
        return gps ? nil : "No GPS yet."
    }
}

enum Cadence {
    /// When to send the next live localisation photo. Saves ~70% cellular/GPU draw once VIO+VPS is locked
    /// while keeping 1 Hz acquisition when unlocked and 3 s / 5 m refresh while walking.
    static func due(locked: Bool, dt: Double, moved: Double) -> Bool {
        if !locked { return dt >= 1.0 }
        if moved < 0.8 { return dt >= 8.0 }
        return dt >= 3.0 || moved >= 5.0
    }
}

/// Lets one photo at a time use a runner. After an interruption a new photo can start while the old one is still being worked on.
actor Turn {
    private var taken = false, waiting: [CheckedContinuation<Void, Never>] = []
    func take() async { if !taken { taken = true; return }; await withCheckedContinuation { waiting.append($0) } }
    func give() { if waiting.isEmpty { taken = false } else { waiting.removeFirst().resume() } }
}

/// A value read and written from more than one thread.
final class Guarded<T> {
    private let lock = NSLock()
    private var value: T
    init(_ v: T) { value = v }
    func get() -> T { lock.lock(); defer { lock.unlock() }; return value }
    func set(_ v: T) { lock.lock(); defer { lock.unlock() }; value = v }
    /// Returns the value and leaves another in its place, in one step.
    func swap(_ v: T) -> T { lock.lock(); defer { lock.unlock() }; let old = value; value = v; return old }
}
