import ARKit
import MapKit
import SceneKit
import SwiftUI

@main struct CornerstoneLiveApp: App { var body: some Scene { WindowGroup { Main() } } }

extension Color {
    static let bottle = Color(red: 0.071, green: 0.212, blue: 0.184), moss = Color(red: 0.184, green: 0.353, blue: 0.310), stone = Color(red: 0.965, green: 0.945, blue: 0.894), lichen = Color(red: 0.737, green: 0.792, blue: 0.733)
    static let brick = Color(red: 0.933, green: 0.416, blue: 0.227), brickDark = Color(red: 0.722, green: 0.271, blue: 0.165), gpsBlue = Color(red: 0.184, green: 0.471, blue: 0.769)
}

/// The logo: a building's corner that is also an arrow, standing on its cornerstone. Also marks your place on the map.
struct Mark: View {
    var light = Color.stone, dark = Color.lichen, base = Color.brick, baseDark = Color.brickDark
    var body: some View {
        Canvas { c, size in
            let k = min(size.width / 624, size.height / 756), dx = (size.width - 624 * k) / 2, dy = (size.height - 756 * k) / 2
            func fill(_ p: [(Double, Double)], _ color: Color) { var q = Path(); q.addLines(p.map { CGPoint(x: dx + ($0.0 - 200) * k, y: dy + ($0.1 - 156) * k) }); q.closeSubpath(); c.fill(q, with: .color(color)) }
            fill([(512, 168), (512, 520), (319, 640)], light); fill([(512, 168), (512, 520), (705, 640)], dark)
            fill([(512, 562), (512, 714), (212, 900), (295, 696)], base); fill([(512, 562), (512, 714), (812, 900), (729, 696)], baseDark)
        }
    }
}

/// The camera, with the matched corners standing on the buildings they belong to.
struct CameraView: UIViewRepresentable {
    let session: ARSession, marks: [SIMD3<Float>]
    final class Memory { var shown: [SIMD3<Float>] = [] }
    func makeCoordinator() -> Memory { Memory() }
    func makeUIView(context: Context) -> ARSCNView { let v = ARSCNView(); v.session = session; v.scene = SCNScene(); v.preferredFramesPerSecond = 30; return v }

    func updateUIView(_ v: ARSCNView, context: Context) {
        guard marks != context.coordinator.shown, let eye = v.pointOfView?.simdWorldPosition else { return }
        context.coordinator.shown = marks
        for p in marks {
            let size = CGFloat(simd_distance(eye, p)) * 0.014, node = SCNNode(); node.simdPosition = p; node.constraints = [SCNBillboardConstraint()]
            for upright in [true, false] {
                let bar = SCNPlane(width: upright ? size * 0.2 : size, height: upright ? size : size * 0.2); bar.firstMaterial?.diffuse.contents = UIColor(red: 1, green: 0.965, blue: 0.875, alpha: 1); bar.firstMaterial?.lightingModel = .constant; bar.firstMaterial?.readsFromDepthBuffer = false
                let b = SCNNode(geometry: bar); b.position = upright ? SCNVector3(Float(-size * 0.4), 0, 0) : SCNVector3(0, Float(size * 0.4), 0); node.addChildNode(b)
            }
            node.opacity = 0; node.runAction(.sequence([.fadeIn(duration: 0.15), .wait(duration: 0.9), .fadeOut(duration: 0.5), .removeFromParentNode()])); v.scene.rootNode.addChildNode(node)
        }
    }
}

struct Main: View {
    @StateObject private var t = Tracker()
    @StateObject private var saved = Recordings()
    @AppStorage("auto") private var auto = true
    @State private var list = false
    @Environment(\.verticalSizeClass) private var tall
    @AppStorage("server") private var server = ""
    @AppStorage("cdnURL") private var cdnURL = "https://tiles.kieransaunders.com"
    @AppStorage("onDevice") private var onDevice = true
    @AppStorage("devMode") private var devMode = false
    @AppStorage("keep") private var keep = true
    @State private var view = MapCameraPosition.automatic
    @State private var follow = true
    @State private var wide = false  // the map fills the screen
    @State private var reached: Bool?
    @StateObject private var game = Game()
    @StateObject private var reports = Reports()
    @StateObject private var coverage = Coverage()
    @State private var finished = false
    @State private var developer = false
    @State private var classic = false  // the technical view, started from Developer mode
    @AppStorage("language") private var language = ""  // redraws the game in the new language
    private var locked: Bool { t.source.hasPrefix("VPS") }

    var body: some View {
        Group { if t.on, t.recorder != nil { recording } else if t.on { if classic { live } else { WalkScreen(t: t, game: game, coverage: coverage, reports: reports) { t.stop(); game.finish(); reports.add(t.tally); finished = true } } } else if finished { DoneScreen(game: game, reports: reports) { finished = false } } else { Home(game: game, coverage: coverage, reports: reports, note: home, start: play) { developer = true }.task { await coverage.refresh(activeCDN) } } }
            .sheet(isPresented: $developer) { start.onChange(of: t.on) { _, on in if on { developer = false } } }
            .sheet(isPresented: $list) { SavedStreets(saved: saved, serverInput: $server, server: address, auto: $auto) }
            .onReceive(NotificationCenter.default.publisher(for: .recorded)) { _ in saved.refresh(); saved.recording = false }
            .onChange(of: t.recorder != nil) { _, on in if on { saved.recording = true } }.onChange(of: server) { saved.server = address }.onChange(of: auto) { saved.automatic = auto }
            .task { Boards.join(); saved.server = address; saved.automatic = auto; await saved.repair() }
    }

    /// Problems that stopped a walk before it began. The rest is said during the walk.
    private var home: String { t.note.hasPrefix("Camera access") ? L("camera_off") : t.note.hasPrefix("Allow location") ? L("location_off") : t.note.hasPrefix("This iPhone") || t.note.hasPrefix("Recording") ? t.note : "" }
    private func play(_ dest: (name: String, place: Square.Place)? = nil) { finished = false; classic = false; game.begin(to: dest); let useLocal = !devMode || onDevice; t.start(server: useLocal ? activeCDN : address, keep: keep, localCDN: useLocal) }

    private var start: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                Mark().frame(maxWidth: 190, maxHeight: 220).frame(maxWidth: .infinity).padding(.vertical, 18).accessibilityHidden(true)
                Text("Cornerstone").font(.system(size: 40, weight: .bold)).tracking(-1)
                Text("Open, privacy-first visual localisation on community-mapped streets.").fixedSize(horizontal: false, vertical: true).font(.title3).foregroundStyle(Color.lichen).padding(.top, 6).padding(.bottom, 22)
                if !t.note.isEmpty { Text(t.note).font(.subheadline).foregroundStyle(Color.brick).padding(.bottom, 12) }
                Button {
                    wide = false; follow = true; classic = true
                    let useLocal = !devMode || onDevice
                    t.start(server: useLocal ? activeCDN : address, keep: keep, localCDN: useLocal)
                } label: {
                    Text(!devMode || onDevice ? "Start" : "Start (Remote PC)").font(.headline).frame(maxWidth: .infinity, minHeight: 54)
                }.background(Color.stone, in: RoundedRectangle(cornerRadius: 15)).foregroundStyle(Color.bottle)
                HStack(spacing: 8) {
                    if let reached { Image(systemName: reached ? "checkmark.circle.fill" : "exclamationmark.circle").foregroundStyle(reached ? Color.lichen : Color.brick) }
                    Text(reached == true ? "Connected to community map CDN · tiles download only for your street" : reached == false ? "Map CDN offline — using cached tiles if available" : "Checking community map CDN…")
                        .font(.footnote).foregroundStyle(Color.lichen)
                }.padding(.top, 10).padding(.bottom, 18)
                Divider().overlay(Color.stone.opacity(0.2))
                Toggle("Developer mode (map your own street)", isOn: $devMode).tint(Color.brick).frame(minHeight: 48).onChange(of: devMode) { check() }
                if devMode {
                    Divider().overlay(Color.stone.opacity(0.2))
                    Picker("Mode", selection: $onDevice) { Text("On-device (S2 CDN)").tag(true); Text("Remote PC").tag(false) }.pickerStyle(.segmented).padding(.vertical, 8).onChange(of: onDevice) { check() }
                    if onDevice {
                        HStack { Text("Map host"); TextField("https://tiles.kieransaunders.com", text: $cdnURL).multilineTextAlignment(.trailing).keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled().foregroundStyle(Color.lichen).onSubmit { check() }
                            if let reached { Image(systemName: reached ? "checkmark" : "xmark").foregroundStyle(reached ? Color.lichen : Color.brick).accessibilityLabel(reached ? "Connected" : "Not answering") } }.frame(minHeight: 48)
                    } else {
                        HStack { Text("My PC"); TextField("http://address:8140", text: $server).multilineTextAlignment(.trailing).keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled().foregroundStyle(Color.lichen).onSubmit { check() }
                            if let reached { Image(systemName: reached ? "checkmark" : "xmark").foregroundStyle(reached ? Color.lichen : Color.brick).accessibilityLabel(reached ? "Connected" : "Not answering") } }.frame(minHeight: 48)
                        Divider().overlay(Color.stone.opacity(0.2))
                        Toggle("Save this walk", isOn: $keep).tint(Color.brick).frame(minHeight: 48)
                    }
                    HStack(spacing: 12) {
                        Button { t.record() } label: { Label("Record a street", systemImage: "record.circle").font(.headline).frame(maxWidth: .infinity, minHeight: 50) }.overlay(RoundedRectangle(cornerRadius: 15).stroke(Color.stone.opacity(0.45)))
                        if !saved.items.isEmpty { Button { list = true } label: { Text("\(saved.items.filter { !$0.sent }.count) to send").font(.headline).frame(minWidth: 100, minHeight: 50) }.overlay(RoundedRectangle(cornerRadius: 15).stroke(Color.stone.opacity(0.45))) }
                    }.padding(.top, 10)
                    Text("Self-hosted mapping: recordings stay on your iPhone and must be processed on your own GPU PC (run_video.py), then submitted as .cbin tiles via GitHub PR. No cloud GPU uploads.").font(.caption).foregroundStyle(Color.lichen.opacity(0.85)).padding(.top, 8)
                }
            }
            .padding(.horizontal, 28).padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        .foregroundStyle(Color.stone).background(Color.bottle.ignoresSafeArea()).environment(\.colorScheme, .dark).task { check() }
    }

    private var live: some View {
        (tall == .compact ? AnyLayout(HStackLayout(spacing: 0)) : AnyLayout(VStackLayout(spacing: 0))) {
            if !wide {
                CameraView(session: t.session, marks: t.marks).ignoresSafeArea(edges: .top).accessibilityLabel("Camera")
                    .overlay(alignment: .topLeading) {
                        Button { t.stop() } label: { Label("Stop", systemImage: "xmark").font(.subheadline.weight(.semibold)).padding(.horizontal, 14).padding(.vertical, 9) }
                            .background(.ultraThinMaterial, in: Capsule()).foregroundStyle(Color.stone).padding(.top, 12).padding(.leading, 16)
                    }
                    .overlay(alignment: .topTrailing) {
                        if t.source.hasPrefix("OSM") {
                            Label("OSM Compass", systemImage: "safari.fill").font(.subheadline.weight(.semibold)).padding(.horizontal, 12).padding(.vertical, 9)
                                .background(Color.gold, in: Capsule()).foregroundStyle(Color.bottle).padding(.top, 12).padding(.trailing, 16)
                        } else if t.note.hasPrefix("This area isn't mapped") {
                            Label("Not mapped", systemImage: "map.fill").font(.subheadline.weight(.semibold)).padding(.horizontal, 12).padding(.vertical, 9)
                                .background(Color.brick, in: Capsule()).foregroundStyle(Color.stone).padding(.top, 12).padding(.trailing, 16)
                        }
                    }
            }
            VStack(spacing: 0) {
                if wide { map; status } else { status; map.frame(maxHeight: tall == .compact ? .infinity : 230) }
            }.background(Color(.systemBackground)).clipShape(UnevenRoundedRectangle(topLeadingRadius: wide ? 0 : 26, topTrailingRadius: wide ? 0 : 26)).padding(.top, wide || tall == .compact ? 0 : -26).frame(maxWidth: tall == .compact && !wide ? 360 : .infinity)
        }.ignoresSafeArea(edges: wide ? .top : .bottom).animation(.snappy, value: wide)
    }

    /// Works upright and sideways.
    private var recording: some View {
        CameraView(session: t.session, marks: []).ignoresSafeArea().accessibilityLabel("Camera")
            .overlay(alignment: .top) { if let a = t.advice { Text(a).font(.title3.weight(.semibold)).padding(.horizontal, 18).padding(.vertical, 11).background(Color.stone, in: RoundedRectangle(cornerRadius: 13)).foregroundStyle(Color.bottle).padding(.top, 14) } }
            .overlay(alignment: .bottom) {
                HStack(spacing: 22) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(String(format: "%d:%02d", Int(t.recorded.seconds) / 60, Int(t.recorded.seconds) % 60)).font(.system(size: 34, weight: .bold)).monospacedDigit()
                        Text("\(Int(t.recorded.metres)) m walked" + (t.gps.map { ", GPS ±\(Int($0.horizontalAccuracy)) m" } ?? "")).font(.subheadline).foregroundStyle(Color.lichen)
                    }
                    Spacer(minLength: 0)
                    Button { t.stop() } label: { Text("Stop").font(.headline).frame(minWidth: 96, minHeight: 50) }.background(Color.brick, in: RoundedRectangle(cornerRadius: 13)).foregroundStyle(Color.bottle)
                }.padding(16).frame(maxWidth: 460).background(Color.bottle, in: RoundedRectangle(cornerRadius: 22)).foregroundStyle(Color.stone).padding(14)
            }
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(alignment: .firstTextBaseline) {
                Text(t.here == nil ? "–" : wide && t.gpsOff != nil ? String(format: "%.1f m", t.gpsOff!) : t.error < 0.5 ? String(format: "±%.0f cm", max(1, t.error * 100)) : String(format: t.error < 2 ? "±%.1f m" : "±%.0f m", t.error)).font(.system(size: 50, weight: .bold)).monospacedDigit().foregroundStyle(locked ? Color.primary : Color.gpsBlue)
                Spacer(); Label(locked ? "Locked on" : t.source, systemImage: locked ? "square.fill" : "circle.fill").font(.subheadline.weight(.semibold)).foregroundStyle(locked ? Color.brick : Color.gpsBlue)
            }
            Text(line).font(.subheadline).foregroundStyle(.secondary)
            if wide {
                HStack(spacing: 20) { Label("Cornerstone", systemImage: "square.fill").foregroundStyle(Color.brick); Label("GPS", systemImage: "circle.fill").foregroundStyle(Color.gpsBlue); Spacer(); Text("\(t.sure) of \(t.asked) photos").foregroundStyle(.secondary) }.font(.footnote)
                Button { t.stop() } label: { Text("Stop").font(.headline).frame(maxWidth: .infinity, minHeight: 50) }.background(Color.bottle, in: RoundedRectangle(cornerRadius: 15)).foregroundStyle(Color.stone).padding(.top, 6)
            }
        }.padding(.horizontal, 24).padding(.vertical, 18)
    }

    private var line: String {
        if !t.smooth { return "Hard to track here. Move slowly, or find more light." }
        if wide, t.gpsOff != nil { return "GPS is off by about this much here" }
        if t.note.hasPrefix("Server") || t.note.hasPrefix("GPS") || t.note.hasPrefix("Camera") || t.note.hasPrefix("Add CoreML") || t.note.hasPrefix("No S2") || t.note.hasPrefix("No map") || t.note.hasPrefix("Map download") || t.note.hasPrefix("This area") || t.note.hasPrefix("Unmapped street") || t.note.hasPrefix("OSM Compass") { return t.note }
        return locked ? "\(t.corners) corners match · map-relative precision (~20–50 cm OSM offset)." : "Point the camera along the road and keep walking."
    }

    private var map: some View {
        Map(position: $view) {
            if t.gpsPath.count > 1 { MapPolyline(coordinates: t.gpsPath).stroke(Color.gpsBlue, style: StrokeStyle(lineWidth: 4, lineCap: .round, dash: [1, 8])) }
            if t.path.count > 1 { MapPolyline(coordinates: t.path).stroke(Color.brick, style: StrokeStyle(lineWidth: 6, lineCap: .round, lineJoin: .round)) }
            if !locked, let g = t.gps { MapCircle(center: g.coordinate, radius: g.horizontalAccuracy).foregroundStyle(Color.gpsBlue.opacity(0.14)) }
            if let h = t.here { Annotation("", coordinate: h) { Mark(light: locked ? .bottle : .gray, dark: locked ? .moss : .secondary, base: locked ? .brick : .gray, baseDark: locked ? .brickDark : .secondary).frame(width: 34, height: 42).shadow(color: .white, radius: 2).rotationEffect(.degrees(wide ? t.heading : 0)) } }
        }
        .mapStyle(.standard(emphasis: .muted, pointsOfInterest: .excludingAll)).mapControlVisibility(.hidden)
        .onMapCameraChange { _ in if view.positionedByUser { follow = false } }
        .onReceive(t.$here) { h in if follow, let h { view = .camera(MapCamera(centerCoordinate: h, distance: wide ? 420 : 160, heading: wide ? 0 : t.heading)) } }
        .overlay(alignment: .bottomTrailing) {
            HStack { if !follow { Button("Follow me") { follow = true } }; Button { wide.toggle(); follow = true } label: { Image(systemName: wide ? "camera.fill" : "arrow.up.left.and.arrow.down.right").frame(width: 28, height: 28) }.accessibilityLabel(wide ? "Show the camera" : "Show the whole walk") }
                .buttonStyle(.borderedProminent).tint(Color.bottle).padding(14).padding(.bottom, wide ? 0 : 16)
        }
    }

    private var address: String { normalizeURL(server, defaultScheme: "http://") }
    private var activeCDN: String { normalizeURL(cdnURL, defaultScheme: "https://") }
    private func normalizeURL(_ raw: String, defaultScheme: String) -> String {
        let s = raw.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "/")))
        if s.isEmpty || s.contains("://") { return s }
        return defaultScheme + s
    }
    private func check() {
        let useLocal = !devMode || onDevice
        let probe = useLocal ? (activeCDN + "/index.json") : (address + "/health")
        guard let u = URL(string: probe), u.host != nil else { reached = nil; return }
        URLSession.shared.dataTask(with: URLRequest(url: u, timeoutInterval: 4)) { _, r, _ in let ok = (r as? HTTPURLResponse)?.statusCode == 200; DispatchQueue.main.async { reached = ok } }.resume()
    }
}

/// Recorded streets: send them to the PC over Wi-Fi, or delete them.
struct SavedStreets: View {
    @ObservedObject var saved: Recordings
    @Binding var serverInput: String
    let server: String
    @Binding var auto: Bool
    @State private var gone: Recordings.Item?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        Text("PC Wi-Fi address")
                        TextField("http://192.168.0.x:8140", text: $serverInput)
                            .multilineTextAlignment(.trailing)
                            .keyboardType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .foregroundStyle(.secondary)
                    }
                    Toggle("Send on Wi-Fi by itself", isOn: $auto).tint(Color.brick)
                } footer: {
                    Text("Use your PC's local Wi-Fi IP (http://192.168.x.x:8140) or Tailscale HTTPS (https://….ts.net). Plain HTTP to 100.x.x.x is blocked by iOS App Transport Security.")
                }
                if !saved.problem.isEmpty { Text(saved.problem).foregroundStyle(Color.brickDark) }
                ForEach(saved.items) { i in
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) { Text(when(i.id)).font(.headline); Text(String(format: "%.0f min, %.0f m, %.1f GB", i.minutes, i.metres, Double(i.bytes) / 1e9)).font(.subheadline).foregroundStyle(.secondary) }
                            Spacer()
                            if saved.sending == i.id { Button("Pause") { saved.pause() }.buttonStyle(.bordered) } else if i.sent { Label("Sent", systemImage: "checkmark").font(.subheadline.weight(.semibold)).foregroundStyle(Color.moss) } else { Button("Send") { saved.resume(i) }.buttonStyle(.borderedProminent).tint(Color.bottle).disabled(saved.sending != nil || server.isEmpty || !saved.wifi) }
                        }
                        if saved.sending == i.id { ProgressView(value: min(saved.share, 1)).tint(Color.brick).accessibilityLabel("Sent so far") }
                    }.swipeActions { if saved.sending != i.id { Button("Delete") { gone = i }.tint(.red) } }
                }
                Text(server.isEmpty ? "Enter your PC's Wi-Fi address above to send." : !saved.wifi ? "Waiting for Wi-Fi. Nothing is sent over mobile data." : "Keep the app open while sending. Sent streets stay on this iPhone until you delete them (or copy them from the Files app).").font(.footnote).foregroundStyle(.secondary)
            }
            .navigationTitle("Recorded streets").navigationBarTitleDisplayMode(.inline).toolbar { Button("Done") { dismiss() } }
            .confirmationDialog(gone?.sent == true ? "Delete this street from the iPhone? Your PC keeps its copy." : "This street has not been sent. Delete the only copy?", isPresented: Binding(get: { gone != nil }, set: { if !$0 { gone = nil } }), titleVisibility: .visible) { Button("Delete", role: .destructive) { if let g = gone { saved.delete(g) }; gone = nil } }
        }
    }

    private func when(_ id: String) -> String { let f = DateFormatter(); f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = "yyyy-MM-dd-HH-mm-ss"; return f.date(from: String(id.dropFirst(7))).map { $0.formatted(date: .abbreviated, time: .shortened) } ?? id }
}
