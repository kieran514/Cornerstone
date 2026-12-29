import Foundation

/// Anonymous counts after a walk, only if the player said yes, so that failures and squares that have gone out of date can be seen (server/).
/// Nothing in a report names the person, the phone or the route. Without an address in Info.plist (CSReportURL) nothing is asked and nothing is sent.
@MainActor final class Reports: ObservableObject {
    enum Choice: String { case unasked, yes, no }
    @Published private(set) var last = ""  // the newest report, word for word, for the player to read
    @Published var choice: Choice { didSet { UserDefaults.standard.set(choice.rawValue, forKey: "reports"); if choice != .yes { try? FileManager.default.removeItem(at: file) } } }
    @Published private(set) var asked: Set<String> = Set(UserDefaults.standard.stringArray(forKey: "wanted") ?? [])
    let host: URL?
    private let file = URL.applicationSupportDirectory.appending(path: "reports.json")
    private let session: URLSession = { let c = URLSessionConfiguration.ephemeral; c.httpCookieStorage = nil; c.urlCache = nil; c.timeoutIntervalForRequest = 10; return URLSession(configuration: c) }()

    init() {
        choice = Choice(rawValue: UserDefaults.standard.string(forKey: "reports") ?? "") ?? .unasked
        host = (Bundle.main.object(forInfoDictionaryKey: "CSReportURL") as? String).flatMap { $0.hasPrefix("https://") ? URL(string: $0) : nil }
    }

    static var version: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev" }
    static var phone: String { var s = utsname(); uname(&s); return withUnsafeBytes(of: &s.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) } }

    func add(_ t: Tally) {
        let r = t.reports(app: Self.version, phone: Self.phone, day: Self.day(Date())); guard !r.isEmpty else { return }
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys]; last = (try? e.encode(r)).map { String(decoding: $0, as: UTF8.self) } ?? ""
        guard host != nil, choice != .no else { return }
        save(Array((waiting + r).suffix(20))); if choice == .yes { send() }  // unasked: kept on the phone until the player has chosen
    }

    static func day(_ d: Date) -> String { Rules.day(d, TimeZone(identifier: "UTC")!) }
    /// Older than six days is too late: the server takes one week.
    private var waiting: [Tally.Report] { let old = Self.day(Date().addingTimeInterval(-6 * 86400)); return ((try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([Tally.Report].self, from: $0) } ?? []).filter { $0.day >= old } }
    private func save(_ r: [Tally.Report]) { try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true); try? JSONEncoder().encode(r).write(to: file, options: .atomic) }
    private var sending = false

    /// What did not get through is tried again after the next walk. What the server refuses is dropped.
    func send() {
        guard choice == .yes, !sending, let host else { return }; sending = true
        Task {
            while let r = waiting.first, choice == .yes, let code = await post(host.appending(path: "v1/report"), r) { if code == 429 || code >= 500 { break }; save(Array(waiting.dropFirst())) }
            sending = false
        }
    }

    /// "Ask for this street": the player's own tap sends this one square.
    func want(_ square: String) { guard let host, !asked.contains(square) else { return }; Task { if let c = await post(host.appending(path: "v1/want"), ["cell": square]), c < 300 { asked.insert(square); UserDefaults.standard.set(Array(asked), forKey: "wanted") } } }

    private func post<T: Encodable>(_ u: URL, _ body: T) async -> Int? {
        var q = URLRequest(url: u); q.httpMethod = "POST"; q.setValue("application/json", forHTTPHeaderField: "Content-Type"); q.setValue("Cornerstone", forHTTPHeaderField: "User-Agent"); q.setValue("*", forHTTPHeaderField: "Accept-Language"); q.httpBody = try? JSONEncoder().encode(body)
        return ((try? await session.data(for: q))?.1 as? HTTPURLResponse)?.statusCode
    }
}
