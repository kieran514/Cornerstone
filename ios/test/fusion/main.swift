import Foundation
// Replays "V t a b up yaw", "G lat lon accuracy", "P lat lon up yaw corners a b up yaw" lines through the app's own Fusion and prints where it thinks it is after every V.
let f = Fusion(); var v: Vio?; var out = ""
while let l = readLine() {
    let q = l.split(separator: " "), x = q.dropFirst().map { Double($0)! }
    switch q[0] {
    case "V": v = Vio(a: x[1], b: x[2], up: x[3], yaw: x[4]); f.moved(v!, t: x[0])
        if let a = f.now(), let o = f.origin { let w = o.world(a.p); let sc = a.source == .vps ? 2 : a.source == .compass ? 3 : a.source == .vio ? 1 : 0; out += "\(x[0]) \(w.lat) \(w.lon) \(a.p.up) \(a.yaw.map { $0 * 180 / .pi } ?? .nan) \(a.error) \(sc)\n" }
    case "G": f.sawGPS(lat: x[0], lon: x[1], accuracy: x[2], at: v)
    case "C": f.sawCompass(lat: x[0], lon: x[1], yaw: x[2], sdPos: x[3], sdYawDeg: x[4], at: Vio(a: x[5], b: x[6], up: x[7], yaw: x[8]))
    case "CA": f.sawCompass(lat: x[0], lon: x[1], yaw: x[2], sdPos: x[3], sdYawDeg: x[4], varE: x[5], covEN: x[6], varN: x[7], at: Vio(a: x[8], b: x[9], up: x[10], yaw: x[11]))
    case "R": f.reset(); v = nil
    default: f.sawVPS(lat: x[0], lon: x[1], up: x[2], yaw: x[3], corners: Int(x[4]), at: Vio(a: x[5], b: x[6], up: x[7], yaw: x[8]))
    }
}
print(out, terminator: "")
