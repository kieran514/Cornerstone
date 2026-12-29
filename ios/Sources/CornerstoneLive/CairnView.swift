import SceneKit
import SwiftUI

/// Procedural 3D weathered river-stone Cairn builder for real-street AR placement (`StreetView`).
/// Anchored directly to S2 cells at centimetre VPS accuracy rather than a standalone stacking game.
@MainActor enum Hill {
    /// A river stone: a sphere pressed flat and worn unevenly, always deterministic for a given seed.
    /// Gold runs through it when earned alongside a claimed keystone.
    static func mesh(_ s: Stone, level: Int) -> SCNNode {
        let q = Cairn.shape(s, level: level), rows = 36, cols = 56, k = s.seed.truncatingRemainder(dividingBy: 97)
        func r(_ i: Double) -> Double { let v = sin((s.seed + i) * 127.1 + 11.7) * 43758.5453; return v - v.rounded(.down) }
        func worn(_ x: Double, _ y: Double, _ z: Double) -> Double {
            1 + 0.045 * sin(2.1 * x + k) * cos(1.7 * z + k * 2) + 0.03 * sin(3.3 * z + k * 3 + y) + 0.02 * cos(4.1 * x - 2.3 * z + k)
        }
        let base = [(0.80, 0.74, 0.65), (0.62, 0.61, 0.61), (0.72, 0.56, 0.46), (0.86, 0.83, 0.77), (0.55, 0.50, 0.47)][Int(r(0.3) * 5) % 5]
        var p: [SIMD3<Double>] = [], c: [Float] = [], ix: [Int32] = []
        for i in 0...rows {
            for j in 0...cols {
                let a = Double(i) / Double(rows) * .pi, b = Double(j) / Double(cols) * 2 * .pi
                let x = sin(a) * cos(b), y = cos(a), z = sin(a) * sin(b), w = worn(x, y, z)
                p.append([x * q.w * w, (y < 0 ? -1 : 1) * pow(abs(y), 0.8) * q.h, z * q.w * 0.86 * w])
                let vein = s.gold ? exp(-pow((y - 0.35 * sin(b * 1.0 + k) - 0.1 * sin(3 * b + k)) / 0.05, 2)) : 0
                let g = 0.93 + 0.07 * sin(9 * x + 5 * y + k) * sin(7 * z + k)
                c += [Float(base.0 * g * (1 - vein) + 1.0 * vein), Float(base.1 * g * (1 - vein) + 0.72 * vein), Float(base.2 * g * (1 - vein) + 0.22 * vein), 1]
            }
        }
        for i in 0..<rows {
            for j in 0..<cols {
                let o = Int32(i * (cols + 1) + j), d = o + Int32(cols + 1)
                ix += [o, o + 1, d, o + 1, d + 1, d]
            }
        }
        var n = [SIMD3<Double>](repeating: .zero, count: p.count)
        for t in stride(from: 0, to: ix.count, by: 3) {
            let (a, b, e) = (Int(ix[t]), Int(ix[t + 1]), Int(ix[t + 2]))
            let f = simd_cross(p[b] - p[a], p[e] - p[a])
            n[a] += f; n[b] += f; n[e] += f
        }
        for i in 0...rows {
            let a = i * (cols + 1), m = n[a] + n[a + cols]
            n[a] = m; n[a + cols] = m
        }
        for end in [0, rows] {
            let a = end * (cols + 1)
            for j in 0...cols { n[a + j] = [0, end == 0 ? 1 : -1, 0] }
        }
        let colours = SCNGeometrySource(
            data: c.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .color, vectorCount: p.count, usesFloatComponents: true,
            componentsPerVector: 4, bytesPerComponent: 4, dataOffset: 0, dataStride: 16
        )
        let geo = SCNGeometry(
            sources: [
                SCNGeometrySource(vertices: p.map { SCNVector3($0.x, $0.y, $0.z) }),
                SCNGeometrySource(normals: n.map { let u = simd_normalize($0); return SCNVector3(u.x, u.y, u.z) }),
                colours,
            ],
            elements: [SCNGeometryElement(indices: ix, primitiveType: .triangles)]
        )
        geo.firstMaterial?.lightingModel = .physicallyBased
        geo.firstMaterial?.roughness.contents = 0.62
        let out = SCNNode(geometry: geo)
        out.eulerAngles.y = Float(r(0.5) - 0.5) * 0.5
        return out
    }

    /// Build a street-scale 3D stacked stone Cairn node ready to anchor onto real pavement in ARKit (`StreetView`).
    static func buildCairnNode(_ stones: [Stone], scale: Float = 0.30) -> SCNNode {
        let holder = SCNNode()
        let ring = SCNTorus(ringRadius: 0.34, pipeRadius: 0.025)
        let rm = SCNMaterial()
        rm.diffuse.contents = UIColor(Color.gold)
        rm.emission.contents = UIColor(Color.gold).withAlphaComponent(0.55)
        ring.materials = [rm]
        let ringNode = SCNNode(geometry: ring)
        ringNode.position.y = 0.02
        holder.addChildNode(ringNode)

        var y = 0.0
        for (i, s) in stones.enumerated() {
            let sh = Cairn.shape(s, level: i)
            let n = mesh(s, level: i)
            n.scale = SCNVector3(scale, scale, scale)
            n.position = SCNVector3(Float(s.x) * scale, Float(y + sh.h * Double(scale)), 0)
            holder.addChildNode(n)
            y += sh.h * 2.0 * 0.96 * Double(scale)
        }
        return holder
    }
}
