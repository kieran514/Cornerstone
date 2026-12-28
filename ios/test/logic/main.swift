import Foundation
// Runs one function of Logic.swift per input line and prints its answer (tests/test_swift_app.py).
while let l = readLine() {
    let q = l.split(separator: " ").map(String.init), x = q.dropFirst().map { Double($0) ?? .nan }, f = x.map(Float.init)
    switch q[0] {
    case "turned": let t = Turned(x: f[0], y: f[1]); print(t.rawValue, t.sideways, t.angle)
    case "camera": print(Turned(rawValue: UInt32(x[0]))!.camera(Array(f[1...3])).map { String($0) }.joined(separator: " "))
    case "upvec": print(Turned(rawValue: UInt32(x[0]))!.uprightVec(Array(f[1...3])).map { String($0) }.joined(separator: " "))
    case "columns": print(Files.frames); print(Files.gps); print(Files.all.joined(separator: ","))
    case "frame": print(Files.frame(t: x[0], p: Array(f[1...3]), q: Array(f[4...7]), fx: f[8], fy: f[9], good: x[10] == 1), terminator: "")
    case "fix": print(Files.fix(t: x[0], lat: x[1], lon: x[2], alt: x[3], accuracy: x[4], vertical: x[5], speed: x[6], course: x[7]), terminator: "")
    case "info": print(String(data: Files.info(width: Int(x[0]), height: Int(x[1]), sideways: x[2] == 1, seconds: x[3], metres: x[4], start: x[5] > 0 ? x[5] : nil, repaired: x[6] == 1)!, encoding: .utf8)!)
    case "name": print(Files.name(Date(timeIntervalSince1970: x[0]), TimeZone(identifier: "UTC")!))
    case "allowed": print(Sending.allowed(wifi: x[0] == 1, expensive: x[1] == 1, constrained: x[2] == 1, recording: x[3] == 1))
    case "thin": var p = Array(0..<Int(x[0])); Trail.thin(&p); print(p.count, p.first!, p.last!)
    case "next": switch Sending.next(has: Int64(x[0]), of: Int64(x[1])) { case .go(let n): print("go", n); case .done: print("done"); case .clash: print("clash") }
    case "advice": print(Advice.now(tracking: [.fine, .tooFast, .tooPlain, .other][Int(x[0])], light: x[1] < 0 ? nil : x[1], turning: x[2], tilt: x[3], hot: x[4] == 1, gps: x[5] == 1, rotated: x.count > 6 && x[6] == 1) ?? "-")
    case "due": print(Cadence.due(locked: x[0] == 1, dt: x[1], moved: x[2]))
    default: print("?")
    }
}
