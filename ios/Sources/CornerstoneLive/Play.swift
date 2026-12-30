import ARKit
import GameKit
import MapKit
import SceneKit
import SwiftUI

// The game's screens. Its rules are in Game.swift, its words in ios/strings.json, its colours in App.swift.

extension Color { static let gold = Color(red: 0.957, green: 0.765, blue: 0.353) }

/// The language in use: the player's choice, or the phone's.
enum Language {
    static let names = ["en": "English", "es": "Español", "pt": "Português", "fr": "Français", "de": "Deutsch", "it": "Italiano", "nl": "Nederlands", "pl": "Polski", "tr": "Türkçe", "ru": "Русский", "uk": "Українська", "ar": "العربية", "he": "עברית", "hi": "हिन्दी", "id": "Bahasa Indonesia", "vi": "Tiếng Việt", "th": "ไทย", "ja": "日本語", "ko": "한국어", "zh-Hans": "简体中文", "zh-Hant": "繁體中文"]
    static var now: String { let c = UserDefaults.standard.string(forKey: "language") ?? ""; return Strings.all[c] != nil ? c : Words.pick(Locale.preferredLanguages) }
    static var direction: LayoutDirection { ["ar", "he"].contains(now) ? .rightToLeft : .leftToRight }
    /// The chosen language's words with the region's own units and digits.
    static var locale: Locale { var c = Locale.Components(locale: .current); c.languageComponents = Locale.Language.Components(identifier: now); return Locale(components: c) }
}
func L(_ key: String, _ n: String = "") -> String { Words.text(key, n, in: Language.now) }
func length(_ m: Double, fine: Bool = false) -> String {
    let v = Measurement(value: m, unit: UnitLength.meters)
    return fine ? v.formatted(.measurement(width: .abbreviated, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(1))).locale(Language.locale)) : v.formatted(.measurement(width: .abbreviated, usage: .road).locale(Language.locale))
}

/// The game's memory and the walk that is going on.
@MainActor final class Game: ObservableObject {
    struct Walk { var metres = 0.0, keys = 0, worst = 0.0, squares: [String] = [], seed = Double.random(in: 1...9999) }
    @Published private(set) var save = Save()
    @Published private(set) var walk = Walk()
    @Published private(set) var flash = ""  // good news, shown for a moment
    @Published private(set) var driving = false
    @Published private(set) var route: [CLLocationCoordinate2D] = []
    @Published var destination: (name: String, place: Square.Place)? = nil
    private let file = URL.applicationSupportDirectory.appending(path: "game.json")
    private(set) var last: Square.Place?
    private var target: String?, askedAt = Date.distantPast, flashed = 0

    init() { if let d = try? Data(contentsOf: file), let s = try? JSONDecoder().decode(Save.self, from: d) { save = s } }
    private func keep() { try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true); try? JSONEncoder().encode(save).write(to: file, options: .atomic) }
    var today: Save.Day { save.days[Rules.day(Date())] ?? Save.Day() }

    func begin(to dest: (name: String, place: Square.Place)? = nil) { walk = Walk(); last = nil; target = nil; route = []; flash = ""; driving = false; destination = dest; askedAt = .distantPast }
    func clearDestination() { destination = nil; target = nil; route = []; askedAt = .distantPast }

    /// Twice a second, with the joined position.
    func moved(_ p: Square.Place, error: Double, speed: Double, locked: Bool, gpsOff: Double?) {
        driving = speed >= Rules.slowest; guard Rules.counts(error: error, speed: speed) else { return }
        if let l = last { let d = Square.metres(l, p); if d > 30 { last = p } else if d >= 3 { walk.metres += d; save.days[Rules.day(Date()), default: Save.Day()].metres += d; last = p } } else { last = p }  // a jump is a correction, not a walk
        if locked, let g = gpsOff { walk.worst = max(walk.worst, g) }
        if let dest = destination, Square.metres(p, dest.place) < 18 { destination = nil; route = []; say("Arrived: \(dest.name)") }
        let s = Square.at(p.lat, p.lon), news = save.step(s, anchored: locked, day: Rules.day(Date()))
        if news != .none { if !walk.squares.contains(s) { walk.squares.append(s) }; say(L(news == .anchored ? "locked" : "squares")); keep() }
        if destination != nil { if route.isEmpty || Date().timeIntervalSince(askedAt) > 30 { lead(from: p) } }
        else if target == nil || save.lit[target!] != nil || Date().timeIntervalSince(askedAt) > 60 { lead(from: p) }
    }

    func found(_ square: String) { guard save.keys.insert(square).inserted else { return }; walk.keys += 1; save.days[Rules.day(Date()), default: Save.Day()].keys += 1; keep(); say(L("key_found")) }
    func dropCairn(at place: Square.Place, up: Double = 0.0) {
        save.dropCairn(at: place, up: up, day: Rules.day(Date()))
        keep()
        UIImpactFeedbackGenerator(style: .heavy).impactOccurred()
        say("Cairn anchored to street!")
    }
    func finish() { save.finish(metres: walk.metres, keys: walk.keys, worst: walk.worst, seed: walk.seed); route = []; keep(); Boards.send(save) }
    func place(_ pile: [Stone], fell: Int?) {
        let before = Cairn.pile(save.stones).count, base = before == Cairn.tallest ? save.stones : Array(save.stones.dropLast(before))
        save.stones = base + (fell.map { Array(pile.prefix($0)) } ?? pile); save.waiting = nil; keep(); Boards.send(save)
    }

    private func say(_ s: String) { flash = s; flashed += 1; let n = flashed; UINotificationFeedbackGenerator().notificationOccurred(.success); Task { try? await Task.sleep(for: .seconds(2.2)); if n == flashed { flash = "" } } }

    /// Along real footpaths to the chosen destination (or nearest dark square in free-roam). Without a route there are no arrows.
    private func lead(from p: Square.Place) {
        guard Date().timeIntervalSince(askedAt) > 6 else { return }; askedAt = Date()
        let goalCoord: Square.Place
        let tokenTag: String
        if let dest = destination {
            goalCoord = dest.place; tokenTag = "dest:" + dest.name; target = tokenTag
        } else {
            target = Rules.next(from: p, lit: save.lit)
            guard let t = target, let c = Square.centre(t) else { route = []; return }
            goalCoord = c; tokenTag = t
        }
        let q = MKDirections.Request(); q.transportType = .walking; q.source = MKMapItem(placemark: MKPlacemark(coordinate: .init(latitude: p.lat, longitude: p.lon))); q.destination = MKMapItem(placemark: MKPlacemark(coordinate: .init(latitude: goalCoord.lat, longitude: goalCoord.lon)))
        Task { let r = try? await MKDirections(request: q).calculate().routes.first; guard target == tokenTag else { return }
            guard let line = r?.polyline else { route = []; return }
            var all = [CLLocationCoordinate2D](repeating: .init(), count: line.pointCount); line.getCoordinates(&all, range: NSRange(location: 0, length: line.pointCount)); route = all }
    }
}

/// World boards through Game Center: free, no server, no names of places. They need the paid developer membership, so they are off until CSGameCenter is set in Info.plist.
@MainActor enum Boards {
    static let on = Bundle.main.object(forInfoDictionaryKey: "CSGameCenter") as? Bool ?? false
    static func join() { guard on else { return }; GKLocalPlayer.local.authenticateHandler = { c, _ in if let c { UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow?.rootViewController }.first?.present(c, animated: true) } } }
    static func send(_ s: Save) {
        guard on, GKLocalPlayer.local.isAuthenticated else { return }
        for (id, v) in [("squares", s.lit.count), ("keystones", s.keys.count), ("cairn", Cairn.pile(s.stones).count)] { GKLeaderboard.submitScore(v, context: 0, player: GKLocalPlayer.local, leaderboardIDs: ["org.cornerstone.live." + id]) { _ in } }
    }
    static func show() { GKAccessPoint.shared.trigger(state: .leaderboards) {} }
}

struct Solid: ButtonStyle {
    var main = true
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(.title3, design: .rounded, weight: .bold)).lineLimit(1).minimumScaleFactor(0.7).padding(.horizontal, 26).frame(minHeight: 56).foregroundStyle(main ? Color.bottle : .stone)
            .background { ZStack { if main { RoundedRectangle(cornerRadius: 18).fill(Color.brickDark).offset(y: 5) }; RoundedRectangle(cornerRadius: 18).fill(main ? Color.brick : .bottle).offset(y: main && c.isPressed ? 4 : 0) } }.offset(y: c.isPressed ? 1 : 0)
    }
}
struct Figure: View {
    let value: String, name: String
    var body: some View { VStack(alignment: .leading, spacing: 1) { Text(value).font(.system(.title, design: .rounded, weight: .heavy)).monospacedDigit(); Text(name).font(.system(.footnote, design: .rounded, weight: .medium)).opacity(0.85) }.lineLimit(1).minimumScaleFactor(0.6).accessibilityElement(children: .combine) }
}

/// Which squares of the world have a map, plus PR-verified Map Pioneers derived from merged `.cbin` tiles (or `contributors.json`).
@MainActor final class Coverage: ObservableObject {
    struct Pioneer: Identifiable, Decodable, Equatable { var id: String { handle }; let handle: String; let cells: Int; let km: Double }
    @Published private(set) var mapped: Set<String> = []
    @Published private(set) var pioneers: [Pioneer] = []
    private struct Index: Decodable { let cells: [String]; let files: [String: [String]]? }
    private struct ContribFile: Decodable { let pioneers: [Pioneer] }
    private let file = URL.applicationSupportDirectory.appending(path: "index.json")
    init() { if let d = try? Data(contentsOf: file) { read(d) } }
    private func read(_ d: Data) {
        guard let i = try? JSONDecoder().decode(Index.self, from: d) else { return }
        if Set(i.cells) != mapped { mapped = Set(i.cells) }
        if pioneers.isEmpty, let files = i.files { pioneers = Self.derivePioneers(files) }
    }
    /// Fallback contributor counts derived straight from merged tile filenames when `contributors.json` is absent.
    private static func derivePioneers(_ files: [String: [String]]) -> [Pioneer] {
        var byHandle: [String: Set<String>] = [:]
        for (cell, list) in files {
            for name in list {
                let parts = name.split(separator: ".")
                let tag = parts.count >= 3 ? String(parts[1]) : "core"
                let handle: String
                if tag.hasPrefix("walk") || tag.hasPrefix("d") || tag.hasPrefix("mly") || tag == "core" { handle = "@kieran514" }
                else { handle = "@" + (tag.split(separator: "_").first.map(String.init) ?? tag) }
                byHandle[handle, default: []].insert(cell)
            }
        }
        return byHandle.map { Pioneer(handle: $0.key, cells: $0.value.count, km: Double($0.value.count) * 0.16) }
            .sorted { ($0.cells, $0.handle) > ($1.cells, $1.handle) }
    }
    func refresh(_ host: String) async {
        if let u = URL(string: host + "/index.json"), let (d, r) = try? await URLSession.shared.data(from: u), (r as? HTTPURLResponse)?.statusCode == 200 {
            read(d); try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true); try? d.write(to: file, options: .atomic)
        }
        if let cu = URL(string: host + "/contributors.json"), let (cd, cr) = try? await URLSession.shared.data(from: cu), (cr as? HTTPURLResponse)?.statusCode == 200,
           let parsed = try? JSONDecoder().decode(ContribFile.self, from: cd), !parsed.pioneers.isEmpty {
            pioneers = parsed.pioneers
        }
    }
}

private func ring(_ s: String) -> [CLLocationCoordinate2D] { Square.corners(s).map { CLLocationCoordinate2D(latitude: $0.lat, longitude: $0.lon) } }

/// The squares you walked, on the small map. Anchored ones are gold.
struct Lights: MapContent {
    let lit: [String: Int]
    var body: some MapContent { ForEach(lit.keys.sorted(), id: \.self) { s in MapPolygon(coordinates: ring(s)).foregroundStyle((lit[s] == 2 ? Color.gold : .brick).opacity(0.18)).stroke(lit[s] == 2 ? Color.gold : .brick, lineWidth: 2) } }
}

/// Apple's own 3D world: grey where nobody has mapped, in colour where someone has, plus pins for your street-anchored 3D Cairns.
struct Globe: UIViewRepresentable {
    let mapped: Set<String>, lit: [String: Int], cairns: [CairnPin]
    final class Grey: MKPolygon {}
    final class Lit: MKPolygon { var gold = false }
    final class CairnMark: MKPointAnnotation {}
    final class Keeper: NSObject, MKMapViewDelegate {
        var mapped: Set<String>?, lit: [String: Int] = [:], cairns: [CairnPin] = [], placed = false
        func mapView(_ m: MKMapView, rendererFor o: MKOverlay) -> MKOverlayRenderer {
            if let g = o as? Grey { let r = MKPolygonRenderer(polygon: g); r.fillColor = .gray; r.blendMode = .saturation; return r }  // takes the colour out and leaves the light
            guard let l = o as? Lit else { return MKOverlayRenderer(overlay: o) }; let r = MKPolygonRenderer(polygon: l), c = UIColor(l.gold ? Color.gold : .brick); r.fillColor = c.withAlphaComponent(0.2); r.strokeColor = c; r.lineWidth = 2; return r
        }
        func mapView(_ m: MKMapView, viewFor annotation: MKAnnotation) -> MKAnnotationView? {
            guard annotation is CairnMark else { return nil }
            let id = "cairnPin"
            let v = (m.dequeueReusableAnnotationView(withIdentifier: id) as? MKMarkerAnnotationView) ?? MKMarkerAnnotationView(annotation: annotation, reuseIdentifier: id)
            v.annotation = annotation
            v.markerTintColor = UIColor(Color.brick)
            v.glyphTintColor = UIColor(Color.gold)
            v.glyphImage = UIImage(systemName: "circle.hexagongrid.fill")
            v.displayPriority = .required
            return v
        }
        func mapView(_ m: MKMapView, didUpdate u: MKUserLocation) { guard !placed, let c = u.location?.coordinate else { return }; placed = true; m.setCamera(MKMapCamera(lookingAtCenter: c, fromDistance: 1500, pitch: 50, heading: 0), animated: true) }
    }
    func makeCoordinator() -> Keeper { Keeper() }
    func makeUIView(context: Context) -> MKMapView {
        let m = MKMapView(); m.delegate = context.coordinator; m.preferredConfiguration = MKImageryMapConfiguration(elevationStyle: .realistic); m.showsCompass = false
        m.showsUserLocation = [.authorizedWhenInUse, .authorizedAlways].contains(CLLocationManager().authorizationStatus); return m  // the question is asked on the first walk, not before
    }
    func updateUIView(_ m: MKMapView, context: Context) {
        let k = context.coordinator; guard k.mapped != mapped || k.lit != lit || k.cairns != cairns else { return }; k.mapped = mapped; k.lit = lit; k.cairns = cairns; m.removeOverlays(m.overlays)
        let w = MKMapRect.world, p = [MKMapPoint(x: w.minX, y: w.minY), MKMapPoint(x: w.maxX, y: w.minY), MKMapPoint(x: w.maxX, y: w.maxY), MKMapPoint(x: w.minX, y: w.maxY)]
        m.addOverlay(Grey(points: p, count: 4, interiorPolygons: mapped.map { let c = ring($0); return MKPolygon(coordinates: c, count: c.count) }), level: .aboveLabels)
        for (s, v) in lit { let c = ring(s), l = Lit(coordinates: c, count: c.count); l.gold = v == 2; m.addOverlay(l, level: .aboveLabels) }
        m.removeAnnotations(m.annotations.filter { $0 is CairnMark })
        for pin in cairns {
            let a = CairnMark()
            a.coordinate = CLLocationCoordinate2D(latitude: pin.lat, longitude: pin.lon)
            a.title = "Cairn (\(pin.stones.count) stones)"
            a.subtitle = "S2 \(pin.square)"
            m.addAnnotation(a)
        }
    }
}

struct Home: View {
    @ObservedObject var game: Game
    @ObservedObject var coverage: Coverage
    @ObservedObject var reports: Reports
    let note: String, start: ((name: String, place: Square.Place)?) -> Void, developer: () -> Void
    @State private var sheet: Sheet?
    @AppStorage("language") private var language = ""
    enum Sheet: String, Identifiable { case search, world, settings; var id: String { rawValue } }

    var body: some View {
        Globe(mapped: coverage.mapped, lit: game.save.lit, cairns: game.save.cairns).ignoresSafeArea()
            .overlay { LinearGradient(colors: [.clear, Color.bottle.opacity(0.92)], startPoint: .init(x: 0.5, y: 0.35), endPoint: .bottom).ignoresSafeArea().allowsHitTesting(false) }
            .overlay(alignment: .top) {
                HStack(alignment: .top) {
                    HStack(spacing: 8) { Mark().frame(width: 28, height: 34); Text(verbatim: "Cornerstone").font(.system(.headline, design: .rounded, weight: .bold)) }.shadow(color: .black.opacity(0.5), radius: 5)
                    Spacer()
                    VStack(spacing: 10) { side("magnifyingglass", "walk", .search); side("globe", "world", .world); side("slider.horizontal.3", "settings", .settings) }
                }.padding(.horizontal, 20).padding(.top, 10)
            }
            .overlay(alignment: .bottomLeading) {
                VStack(alignment: .leading, spacing: 16) {
                    Text(L("tagline")).font(.system(.largeTitle, design: .rounded, weight: .heavy)).fixedSize(horizontal: false, vertical: true)
                    HStack(alignment: .top, spacing: 26) { Figure(value: game.save.lit.count.formatted(), name: L("squares")); Figure(value: game.save.keys.count.formatted(), name: L("keystones")); Figure(value: game.save.cairns.count.formatted(), name: L("cairn")) }
                    VStack(alignment: .leading, spacing: 9) { goal(L("goal_new"), game.today.squares > 0); goal(L("goal_far", length(300)), game.today.metres >= 300); goal(L("goal_key"), game.today.keys > 0) }
                    if !note.isEmpty { Text(note).font(.system(.subheadline, design: .rounded, weight: .semibold)).foregroundStyle(Color.gold) }
                    Button(L("walk")) { start(nil) }.buttonStyle(Solid()).padding(.top, 4)
                }.padding(.horizontal, 24).padding(.bottom, 18)
            }
            .foregroundStyle(Color.stone).environment(\.colorScheme, .dark).environment(\.layoutDirection, Language.direction)
            .sheet(item: $sheet) { s in
                Group {
                    switch s {
                    case .search: DestinationSheet(near: game.last) { dest in sheet = nil; start(dest) }
                    case .world: WorldSheet(save: game.save, pioneers: coverage.pioneers, totalMapped: coverage.mapped.count)
                    case .settings: SettingsSheet(reports: reports) { sheet = nil; developer() }
                    }
                }.environment(\.layoutDirection, Language.direction).presentationCornerRadius(30)
            }
    }
    private func side(_ icon: String, _ name: String, _ s: Sheet) -> some View { Button { sheet = s } label: { Image(systemName: icon).font(.system(size: 19, weight: .semibold)).frame(width: 48, height: 48).background(Color.bottle, in: RoundedRectangle(cornerRadius: 15)) }.accessibilityLabel(L(name)) }
    private func goal(_ s: String, _ done: Bool) -> some View { HStack(spacing: 10) { Image(systemName: done ? "checkmark.square.fill" : "square").foregroundStyle(Color.gold).font(.system(size: 19, weight: .bold)); Text(s).font(.system(.body, design: .rounded, weight: .medium)).opacity(done ? 0.65 : 1) }.accessibilityElement(children: .combine).accessibilityAddTraits(done ? .isSelected : []) }
}

/// Live autocomplete helper backed by Apple's free MKLocalSearchCompleter.
final class PlaceCompleter: NSObject, ObservableObject, MKLocalSearchCompleterDelegate {
    @Published var suggestions: [MKLocalSearchCompletion] = []
    private let completer = MKLocalSearchCompleter()

    override init() {
        super.init()
        completer.delegate = self
        completer.resultTypes = [.address, .pointOfInterest]
    }

    func bias(near place: Square.Place?) {
        let coord: CLLocationCoordinate2D? = place.map { CLLocationCoordinate2D(latitude: $0.lat, longitude: $0.lon) }
            ?? CLLocationManager().location?.coordinate
        if let c = coord {
            completer.region = MKCoordinateRegion(center: c, latitudinalMeters: 30_000, longitudinalMeters: 30_000)
        }
    }

    func update(_ fragment: String) {
        let q = fragment.trimmingCharacters(in: .whitespacesAndNewlines)
        if q.isEmpty {
            completer.queryFragment = ""
            suggestions = []
        } else {
            completer.queryFragment = q
        }
    }

    func completerDidUpdateResults(_ completer: MKLocalSearchCompleter) {
        suggestions = Array(completer.results.prefix(12))
    }

    func completer(_ completer: MKLocalSearchCompleter, didFailWithError error: Error) {
        // Keep last suggestions or allow manual submit search.
    }
}

/// Optional destination picker using free Apple MKLocalSearchCompleter + MKLocalSearch so AR arrows guide you to any address, station, or cafe.
struct DestinationSheet: View {
    let near: Square.Place?
    let pick: ((name: String, place: Square.Place)) -> Void
    @StateObject private var completer = PlaceCompleter()
    @State private var query = ""
    @State private var results: [MKMapItem] = []
    @State private var searching = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass").foregroundStyle(Color.bottle.opacity(0.6))
                    TextField(
                        "",
                        text: $query,
                        prompt: Text("Where to? (station, street, cafe…)").foregroundStyle(Color.bottle.opacity(0.5))
                    )
                    .foregroundStyle(Color.bottle)
                    .tint(Color.brick)
                    .submitLabel(.search)
                    .onSubmit { search() }
                    .onChange(of: query) { _, newValue in
                        results = []
                        completer.update(newValue)
                    }
                    if !query.isEmpty {
                        Button {
                            query = ""
                            results = []
                            completer.update("")
                        } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(Color.bottle.opacity(0.5))
                        }
                    }
                }
                .padding(12)
                .background(Color.white, in: RoundedRectangle(cornerRadius: 14))
                .overlay { RoundedRectangle(cornerRadius: 14).stroke(Color.bottle.opacity(0.15), lineWidth: 1) }

                if searching { ProgressView().tint(Color.brick) }

                List {
                    if !results.isEmpty {
                        ForEach(results, id: \.self) { item in
                            Button {
                                let c = item.placemark.coordinate
                                pick((item.name ?? query, (c.latitude, c.longitude)))
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.name ?? "Destination").font(.headline).foregroundStyle(Color.bottle)
                                    if let sub = item.placemark.title {
                                        Text(sub).font(.caption).foregroundStyle(Color.bottle.opacity(0.65)).lineLimit(1)
                                    }
                                }
                            }.listRowBackground(Color.clear)
                        }
                    } else {
                        ForEach(completer.suggestions, id: \.self) { item in
                            Button { resolve(item) } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.title).font(.headline).foregroundStyle(Color.bottle)
                                    if !item.subtitle.isEmpty {
                                        Text(item.subtitle).font(.caption).foregroundStyle(Color.bottle.opacity(0.65)).lineLimit(1)
                                    }
                                }
                            }.listRowBackground(Color.clear)
                        }
                    }
                }
                .listStyle(.plain)
                .scrollContentBackground(.hidden)
            }
            .padding(20)
            .background(Color.stone.ignoresSafeArea())
            .foregroundStyle(Color.bottle)
            .navigationTitle("Walk to destination")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button(L("done")) { dismiss() }.tint(Color.brickDark) }
        }
        .environment(\.colorScheme, .light)
        .preferredColorScheme(.light)
        .presentationDetents([.medium, .large])
        .onAppear { completer.bias(near: near) }
    }

    private func resolve(_ item: MKLocalSearchCompletion) {
        searching = true
        let req = MKLocalSearch.Request(completion: item)
        Task {
            let resp = try? await MKLocalSearch(request: req).start()
            searching = false
            if let first = resp?.mapItems.first {
                let c = first.placemark.coordinate
                pick((first.name ?? item.title, (c.latitude, c.longitude)))
            }
        }
    }

    private func search() {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        searching = true
        let req = MKLocalSearch.Request(); req.naturalLanguageQuery = q
        if let p = near {
            req.region = MKCoordinateRegion(center: CLLocationCoordinate2D(latitude: p.lat, longitude: p.lon), latitudinalMeters: 30_000, longitudinalMeters: 30_000)
        }
        Task {
            let resp = try? await MKLocalSearch(request: req).start()
            results = resp?.mapItems ?? []; searching = false
        }
    }
}

struct WorldSheet: View {
    let save: Save
    let pioneers: [Coverage.Pioneer]
    let totalMapped: Int
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text(L("world")).font(.system(.largeTitle, design: .rounded, weight: .heavy))
                LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)], alignment: .leading, spacing: 20) {
                    Figure(value: save.lit.count.formatted(), name: L("squares")); Figure(value: length(save.metres), name: L("walk"))
                    Figure(value: save.keys.count.formatted(), name: L("keystones")); Figure(value: length(save.worst, fine: true), name: L("gps_worst"))
                }
                if !pioneers.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Map Pioneers").font(.system(.title3, design: .rounded, weight: .heavy))
                            Spacer()
                            Text("\(totalMapped) live cells").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        Text("Ranked strictly by PR-verified, merged .cbin map tiles (raw recordings do not count).").font(.caption).foregroundStyle(.secondary)
                        ForEach(Array(pioneers.prefix(10).enumerated()), id: \.element.id) { idx, p in
                            HStack {
                                Text("#\(idx + 1)").font(.subheadline.monospacedDigit().weight(.bold)).foregroundStyle(idx == 0 ? Color.brickDark : .secondary).frame(width: 28, alignment: .leading)
                                Text(p.handle).font(.subheadline.weight(.semibold))
                                Spacer()
                                Text(String(format: "%d cells · ~%.1f km", p.cells, p.km)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }.padding(.vertical, 6).padding(.horizontal, 12).background(Color.bottle.opacity(0.07), in: RoundedRectangle(cornerRadius: 12))
                        }
                    }
                }
                if Boards.on { Button(L("world")) { Boards.show() }.buttonStyle(Solid()) }
            }.padding(28)
        }.frame(maxWidth: .infinity, alignment: .leading).foregroundStyle(Color.bottle).background(Color.stone.ignoresSafeArea()).presentationDetents([.medium, .large])
    }
}

struct SettingsSheet: View {
    @ObservedObject var reports: Reports
    let developer: () -> Void
    @AppStorage("language") private var language = ""
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text(L("settings")).font(.system(.largeTitle, design: .rounded, weight: .heavy))
                HStack { Text(L("language")).font(.headline); Spacer(); Picker(L("language"), selection: $language) { Text(verbatim: "iPhone").tag(""); ForEach(Language.names.sorted { $0.value < $1.value }, id: \.key) { Text(verbatim: $0.value).tag($0.key) } }.tint(Color.brickDark) }
                if reports.host != nil {
                    Divider(); Toggle(isOn: Binding(get: { reports.choice == .yes }, set: { reports.choice = $0 ? .yes : .no })) { Text(L("help_title")).font(.headline) }.tint(Color.brick); Text(L("help_body")).font(.subheadline)
                    if !reports.last.isEmpty { DisclosureGroup(L("see")) { Text(verbatim: reports.last).font(.caption.monospaced()).textSelection(.enabled).environment(\.layoutDirection, .leftToRight).frame(maxWidth: .infinity, alignment: .leading).padding(12).background(Color.bottle, in: RoundedRectangle(cornerRadius: 12)).foregroundStyle(Color.stone) }.tint(Color.brickDark) }
                }
                Divider(); Button(action: developer) { Label { Text(verbatim: "Developer mode") } icon: { Image(systemName: "hammer") }.font(.headline).frame(minHeight: 44) }.tint(Color.brickDark)
            }.padding(28)
        }.foregroundStyle(Color.bottle).background(Color.stone.ignoresSafeArea()).environment(\.colorScheme, .light)
    }
}

/// What the camera view tells the screen.
@MainActor final class Sight: ObservableObject { @Published var side = 0; @Published var near = false; @Published var hold = 0.0 }

/// The street through the camera. Arrows lie on the ground from your feet along the route; a keystone glows where it is on the wall.
struct StreetView: UIViewRepresentable {
    let t: Tracker, game: Game, sight: Sight
    func makeCoordinator() -> Guide3D { Guide3D(t, game, sight) }
    func makeUIView(context: Context) -> ARSCNView { let v = ARSCNView(); v.session = t.session; v.scene = SCNScene(); v.preferredFramesPerSecond = 30; v.autoenablesDefaultLighting = true; context.coordinator.attach(v); return v }
    func updateUIView(_ v: ARSCNView, context: Context) {}
    static func dismantleUIView(_ v: ARSCNView, coordinator: Guide3D) { coordinator.stop() }

    @MainActor final class Guide3D: NSObject {
        private let t: Tracker, game: Game, sight: Sight, root = SCNNode(), stone = SCNNode(); private var arrows: [SCNNode] = [], placedCairns: [String: SCNNode] = [:], link: CADisplayLink?, floor: Float?, ahead: SIMD3<Float>?, key: (LocalVPSRunner.Spot, SIMD3<Float>)?, thought = 0.0, before = 0.0
        private weak var view: ARSCNView?
        init(_ t: Tracker, _ game: Game, _ sight: Sight) { self.t = t; self.game = game; self.sight = sight }

        func attach(_ v: ARSCNView) {
            view = v; let p = UIBezierPath(); p.move(to: .init(x: 0, y: 0.3)); for (x, y) in [(0.42, -0.04), (0.42, -0.24), (0, 0.08), (-0.42, -0.24), (-0.42, -0.04)] { p.addLine(to: .init(x: x, y: y)) }; p.close()
            for _ in 0..<6 { let g = SCNShape(path: p, extrusionDepth: 0.05); g.firstMaterial?.diffuse.contents = UIColor(Color.brick); g.firstMaterial?.emission.contents = UIColor(Color.brick).withAlphaComponent(0.4); let flat = SCNNode(geometry: g); flat.eulerAngles.x = -.pi / 2; let n = SCNNode(); n.addChildNode(flat); n.opacity = 0; arrows.append(n); root.addChildNode(n) }
            let gem = SCNBox(width: 0.34, height: 0.34, length: 0.34, chamferRadius: 0.05); gem.firstMaterial?.diffuse.contents = UIColor(Color.gold); gem.firstMaterial?.emission.contents = UIColor(Color.gold).withAlphaComponent(0.6); stone.geometry = gem; stone.opacity = 0; stone.runAction(.repeatForever(.rotateBy(x: 0, y: .pi, z: 0, duration: 3))); root.addChildNode(stone)
            v.scene.rootNode.addChildNode(root); let l = CADisplayLink(target: self, selector: #selector(tick)); l.preferredFrameRateRange = .init(minimum: 15, maximum: 30); l.add(to: .main, forMode: .common); link = l
        }
        func stop() { link?.invalidate(); link = nil }  // it would keep this object alive

        @objc private func tick(_ l: CADisplayLink) {
            guard let c = view?.pointOfView?.simdWorldTransform else { return }
            let eye = SIMD3(c.columns.3.x, c.columns.3.y, c.columns.3.z), look = -SIMD3(c.columns.2.x, c.columns.2.y, c.columns.2.z), dt = min(0.1, l.timestamp - before); before = l.timestamp
            floor = floor.map { $0 + (eye.y - 1.4 - $0) * 0.05 } ?? eye.y - 1.4
            if l.timestamp - thought > 0.4 { thought = l.timestamp; think(eye) }
            let flat = simd_length(SIMD2(look.x, look.z)), facing = Double(atan2(look.x, -look.z)) * 180 / .pi, reach = Float(l.timestamp.truncatingRemainder(dividingBy: 1.2) / 1.2)
            var side = 0
            if let a = ahead, !game.driving {
                let d = SIMD2(a.x - eye.x, a.z - eye.z), n = simd_length(d) > 0.5 ? simd_normalize(d) : SIMD2(0, -1)
                for (i, node) in arrows.enumerated() { let r = 1.7 + (Float(i) + reach) * 1.1; node.simdPosition = [eye.x + n.x * r, floor!, eye.z + n.y * r]; node.eulerAngles.y = atan2(-n.x, -n.y); node.opacity = CGFloat(min(1, Float(i) + reach) * max(0, min(1, (6 - Float(i) - reach) / 2.5))) * 0.95 }
                side = Guide.side(toward: Double(atan2(d.x, -d.y)) * 180 / .pi, facing: facing, half: 27)
            } else { for n in arrows { n.opacity = 0 } }
            var hold = sight.hold
            if let (spot, p) = key, !game.driving {
                stone.simdPosition = p; stone.opacity = 1; let to = p - eye, off = acos(max(-1, min(1, simd_dot(simd_normalize(to), look)))) * 180 / .pi
                side = Guide.side(toward: Double(atan2(to.x, -to.z)) * 180 / .pi, facing: facing, half: 24); hold = off < 7 ? hold + dt / 1.1 : max(0, hold - dt)
                if hold >= 1 { hold = 0; key = nil; game.found(spot.square) }
            } else { stone.opacity = 0; hold = 0 }
            if flat < 0.3 { side = 0 }  // looking at the ground or the sky, left and right mean nothing
            if sight.side != side { sight.side = side }; if sight.near != (key != nil) { sight.near = key != nil }; if sight.hold != hold { sight.hold = hold }
        }

        private func think(_ eye: SIMD3<Float>) {
            guard let h = t.here else { ahead = nil; key = nil; return }; let me = (lat: h.latitude, lon: h.longitude)
            ahead = Guide.ahead(game.route.map { ($0.latitude, $0.longitude) }, from: me).flatMap { t.inWorld(lat: $0.lat, lon: $0.lon, up: 0) }
            let isLocked = t.source.hasPrefix("VPS")
            key = isLocked ? t.spots.filter { !game.save.keys.contains($0.square) }.compactMap { s in t.inWorld(lat: s.lat, lon: s.lon, up: s.up).map { (s, $0) } }.filter { simd_distance($0.1, eye) < 32 }.min { simd_distance($0.1, eye) < simd_distance($1.1, eye) } : nil

            // Render persistent street-anchored 3D Cairns whenever VPS is locked within 60 m
            var activeIDs: Set<String> = []
            if isLocked {
                for pin in game.save.cairns where Square.metres(me, (pin.lat, pin.lon)) < 60 {
                    guard let pos = t.inWorld(lat: pin.lat, lon: pin.lon, up: pin.up) else { continue }
                    activeIDs.insert(pin.id)
                    let node: SCNNode
                    if let existing = placedCairns[pin.id] {
                        node = existing
                    } else {
                        node = Hill.buildCairnNode(pin.stones)
                        root.addChildNode(node)
                        placedCairns[pin.id] = node
                    }
                    let yGround = floor ?? (pos.y - 1.4)
                    node.simdPosition = SIMD3(pos.x, yGround, pos.z)
                    node.opacity = 1
                }
            }
            for (id, node) in placedCairns where !activeIDs.contains(id) {
                node.removeFromParentNode()
                placedCairns.removeValue(forKey: id)
            }
        }
    }
}

struct WalkScreen: View {
    @ObservedObject var t: Tracker
    @ObservedObject var game: Game
    @ObservedObject var coverage: Coverage
    @ObservedObject var reports: Reports
    let finish: () -> Void
    @StateObject private var sight = Sight()
    @State private var small: MapCameraPosition = .automatic
    @State private var mapExpanded = false
    @State private var bigMap: MapCameraPosition = .automatic
    private var locked: Bool { t.source.hasPrefix("VPS") }
    private var compassLocked: Bool { t.source.hasPrefix("OSM") }
    private var mapped: Bool { t.here.map { coverage.mapped.contains(Square.at($0.latitude, $0.longitude)) } ?? false }
    private var line: (String, String) {
        if game.driving { return (L("driving"), "") }; if !game.flash.isEmpty { return (game.flash, "") }; if t.note.hasPrefix("Allow location") { return (L("location_off"), "") }; if t.note.hasPrefix("Camera") { return (L("camera_off"), "") }
        if !t.smooth { return (L("slow"), "") }; if sight.near { return (L("key_near"), L("key_hold")) }; if locked { return (L("locked"), t.gpsOff.map { L("gps_off", length($0, fine: true)) } ?? "") }
        if compassLocked { return ("OSM Compass", "±\(max(2, Int(t.error.rounded()))) m · unmapped street") }
        return t.trouble.isEmpty ? (L("look"), "") : (L(t.trouble), "")
    }

    var body: some View {
        StreetView(t: t, game: game, sight: sight).ignoresSafeArea().accessibilityHidden(true)
            .saturation(mapped ? 1 : 0).animation(.easeInOut(duration: 1.8), value: mapped)  // the real street is grey until you step into a mapped square
            .overlay { if sight.near { Circle().stroke(Color.stone.opacity(0.7), lineWidth: 3).overlay { Circle().trim(from: 0, to: sight.hold).stroke(Color.gold, style: .init(lineWidth: 7, lineCap: .round)).rotationEffect(.degrees(-90)) }.frame(width: 116, height: 116) } }
            .overlay(alignment: sight.side < 0 ? .leading : .trailing) { if sight.side != 0 { Image(systemName: sight.side < 0 ? "chevron.left" : "chevron.right").font(.system(size: 34, weight: .black)).foregroundStyle(Color.bottle).frame(width: 62, height: 92).background(Color.brick, in: RoundedRectangle(cornerRadius: 20)).padding(12) } }.environment(\.layoutDirection, .leftToRight)  // left stays left in every language
            .overlay(alignment: .top) {
                VStack(spacing: 14) {
                    HStack { Button(L("finish"), action: finish).buttonStyle(Pill()); Spacer(); HStack(spacing: 14) { Label(game.walk.keys.formatted(), systemImage: "diamond.fill").foregroundStyle(Color.gold); Label(game.walk.squares.count.formatted(), systemImage: "square.fill").foregroundStyle(Color.brick) }.font(.system(.headline, design: .rounded, weight: .bold)).padding(.horizontal, 16).frame(minHeight: 46).background(Color.bottle, in: Capsule()) }
                    VStack(spacing: 3) { Text(line.0).font(.system(.title2, design: .rounded, weight: .bold)); if !line.1.isEmpty { Text(line.1).font(.system(.body, design: .rounded, weight: .medium)) } }.multilineTextAlignment(.center).shadow(color: .black.opacity(0.7), radius: 6).accessibilityElement(children: .combine).accessibilityAddTraits(.updatesFrequently)
                    if let dest = game.destination {
                        HStack(spacing: 8) {
                            Image(systemName: "arrow.triangle.turn.up.right.diamond.fill").foregroundStyle(Color.brick)
                            Text(dest.name).font(.caption.weight(.bold)).lineLimit(1)
                            Button { game.clearDestination() } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Color.lichen) }
                        }.padding(.horizontal, 12).padding(.vertical, 6).background(Color.bottle.opacity(0.9), in: Capsule())
                    }
                }.padding(.horizontal, 18).padding(.top, 8).environment(\.layoutDirection, Language.direction)
            }
            .overlay(alignment: .bottom) {
                HStack(alignment: .bottom) {
                    Map(position: $small, interactionModes: []) { Lights(lit: game.save.lit); if game.route.count > 1 { MapPolyline(coordinates: game.route).stroke(Color.brick, style: .init(lineWidth: 5, lineCap: .round)) }; if let h = t.here { Annotation("", coordinate: h) { Mark().frame(width: 24, height: 30) } } }
                        .mapStyle(.standard(emphasis: .muted, pointsOfInterest: .excludingAll)).mapControlVisibility(.hidden).frame(width: 128, height: 128).clipShape(RoundedRectangle(cornerRadius: 26))
                        .overlay { RoundedRectangle(cornerRadius: 26).stroke(Color.bottle, lineWidth: 3) }
                        .overlay(alignment: .topTrailing) {
                            Image(systemName: "arrow.up.left.and.arrow.down.right")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(Color.stone)
                                .padding(6)
                                .background(Color.bottle.opacity(0.85), in: Circle())
                                .padding(7)
                        }
                        .contentShape(RoundedRectangle(cornerRadius: 26))
                        .onTapGesture {
                            if let h = t.here {
                                bigMap = .camera(MapCamera(centerCoordinate: h, distance: 700, heading: t.heading))
                            }
                            mapExpanded = true
                        }
                        .accessibilityLabel("Expand map")
                    Spacer()
                    if locked, let h = t.here {
                        Button {
                            let rad = t.heading * .pi / 180.0
                            let dLat = (2.5 * cos(rad)) / 111_195.0
                            let dLon = (2.5 * sin(rad)) / (111_195.0 * max(0.1, cos(h.latitude * .pi / 180.0)))
                            game.dropCairn(at: (h.latitude + dLat, h.longitude + dLon), up: 0.0)
                        } label: {
                            Label("Place Cairn", systemImage: "circle.hexagongrid.fill")
                        }.buttonStyle(Pill())
                    } else if t.trouble == "unmapped", reports.host != nil, let h = t.here { let s = Square.at(h.latitude, h.longitude); if reports.asked.contains(s) { Text(L("asked")).font(.system(.headline, design: .rounded)).padding(14).background(Color.bottle, in: Capsule()) } else { Button(L("ask")) { reports.want(s) }.buttonStyle(Solid()) } }
                }.padding(18).environment(\.layoutDirection, Language.direction)
            }
            .foregroundStyle(Color.stone)
            .onReceive(t.$here) { h in guard let h else { return }; game.moved((h.latitude, h.longitude), error: t.error, speed: max(0, t.gps?.speed ?? 0), locked: t.source.hasPrefix("VPS"), gpsOff: t.gpsOff); small = .camera(MapCamera(centerCoordinate: h, distance: 420, heading: t.heading)) }
            .sheet(isPresented: $mapExpanded) {
                NavigationStack {
                    Map(position: $bigMap) {
                        Lights(lit: game.save.lit)
                        if game.route.count > 1 {
                            MapPolyline(coordinates: game.route).stroke(Color.brick, style: .init(lineWidth: 5, lineCap: .round))
                        }
                        if let dest = game.destination {
                            Annotation(dest.name, coordinate: CLLocationCoordinate2D(latitude: dest.place.lat, longitude: dest.place.lon)) {
                                Image(systemName: "flag.circle.fill")
                                    .font(.title)
                                    .foregroundStyle(Color.brick, Color.stone)
                            }
                        }
                        if let h = t.here {
                            Annotation("", coordinate: h) { Mark().frame(width: 28, height: 35) }
                        }
                    }
                    .mapStyle(.standard(emphasis: .muted))
                    .mapControls { MapCompass(); MapScaleView() }
                    .ignoresSafeArea(edges: .bottom)
                    .navigationTitle(game.destination?.name ?? "Map")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .topBarLeading) {
                            if let h = t.here {
                                Button {
                                    withAnimation {
                                        bigMap = .camera(MapCamera(centerCoordinate: h, distance: 500, heading: t.heading))
                                    }
                                } label: {
                                    Image(systemName: "location.fill")
                                }.tint(Color.brickDark)
                            }
                        }
                        ToolbarItem(placement: .topBarTrailing) {
                            Button(L("done")) { mapExpanded = false }.tint(Color.brickDark)
                        }
                    }
                }
                .environment(\.colorScheme, .light)
                .preferredColorScheme(.light)
                .presentationDetents([.large])
            }
    }
}
struct Pill: ButtonStyle { func makeBody(configuration c: Configuration) -> some View { c.label.font(.system(.headline, design: .rounded, weight: .bold)).padding(.horizontal, 18).frame(minHeight: 46).background(Color.bottle, in: Capsule()).foregroundStyle(Color.stone).opacity(c.isPressed ? 0.7 : 1) } }

/// A picture to share: the walk's squares as a pattern. No map, no place, no route, so it does not show where you live.
struct Card: View {
    let walk: Game.Walk
    var body: some View {
        let mid = walk.squares.compactMap(Square.centre), s = mid.first.map { f in mid.map { (x: remainder($0.lon - f.lon, 360) * cos(f.lat * .pi / 180), y: -($0.lat - f.lat)) } } ?? []
        VStack(alignment: .leading, spacing: 18) {
            Canvas { c, z in
                guard let x0 = s.map(\.x).min(), let x1 = s.map(\.x).max(), let y0 = s.map(\.y).min(), let y1 = s.map(\.y).max() else { return }
                let one = 0.00135, k = min(z.width / (x1 - x0 + one), z.height / (y1 - y0 + one), 90 / one), a = one * k * 0.9
                for (i, p) in s.enumerated() { let r = CGRect(x: z.width / 2 + (p.x - (x0 + x1) / 2) * k - a / 2, y: z.height / 2 + (p.y - (y0 + y1) / 2) * k - a / 2, width: a, height: a); c.fill(Path(roundedRect: r, cornerRadius: a * 0.18), with: .color(i < walk.keys ? .gold : .brick)) }
            }.frame(height: 250)
            HStack(alignment: .top, spacing: 22) { Figure(value: length(walk.metres), name: L("walk")); Figure(value: walk.keys.formatted(), name: L("keystones")); Figure(value: length(walk.worst, fine: true), name: L("gps_worst")) }
            HStack(spacing: 8) { Mark().frame(width: 22, height: 27); Text(verbatim: "Cornerstone").font(.system(.headline, design: .rounded, weight: .bold)) }
        }.padding(26).frame(width: 360).foregroundStyle(Color.stone).background(Color.bottle).environment(\.layoutDirection, Language.direction)
    }
}

struct DoneScreen: View {
    @ObservedObject var game: Game
    @ObservedObject var reports: Reports
    let close: () -> Void
    @State private var picture: Image?
    var body: some View {
        VStack(spacing: 22) {
            Spacer(); Card(walk: game.walk).clipShape(RoundedRectangle(cornerRadius: 30)); Spacer()
            if reports.host != nil, reports.choice == .unasked {
                VStack(alignment: .leading, spacing: 12) { Text(L("help_title")).font(.system(.title3, design: .rounded, weight: .bold)); Text(L("help_body")).font(.subheadline); HStack { Button(L("help_no")) { reports.choice = .no }.buttonStyle(Pill()); Button(L("help_yes")) { reports.choice = .yes; reports.send() }.buttonStyle(Pill()) } }.padding(20).background(Color.stone, in: RoundedRectangle(cornerRadius: 24)).foregroundStyle(Color.bottle)
            }
            HStack(spacing: 14) {
                if let picture { ShareLink(item: picture, preview: SharePreview("Cornerstone", image: picture)) { Text(L("share")) }.buttonStyle(Solid(main: false)) }
                Button(L("done"), action: close).buttonStyle(Solid())
            }
        }.padding(20).frame(maxWidth: .infinity, maxHeight: .infinity).foregroundStyle(Color.stone).background(LinearGradient(colors: [.moss, .bottle], startPoint: .top, endPoint: .bottom).ignoresSafeArea()).environment(\.layoutDirection, Language.direction)
            .task { let r = ImageRenderer(content: Card(walk: game.walk)); r.scale = 3; picture = r.uiImage.map { Image(uiImage: $0) } }
    }
}
