// First-start assistant (find or download a first model) and the GitHub update check.

import SwiftUI

/// State of the models the assistant offers. The server does the loading (it also serves the templates' downloads), so a
/// download goes on when the assistant is closed and continues after an interruption.
@MainActor
final class SetupModels: ObservableObject {
    struct Item: Identifiable {
        let id, title, note, license, state: String
        let page: URL?
        let size, received: Int
        let installed: Bool
        let error, hint: String?
        var busy: Bool { ["queued", "running", "checking"].contains(state) }
    }
    static let ids = ["sdxl_juggernaut", "sdxl_realvis", "sdxl_base"]
    @Published var items: [Item] = []
    @Published var root = ""
    @Published var free = 0
    @Published var problem: String?

    /// Refreshes the state; returns true when a model has just been finished.
    func refresh(_ server: ServerController) async -> Bool {
        guard let j = await server.modelRequest("", ids: Self.ids), let list = j["items"] as? [[String: Any]] else { return false }
        let before = Set(items.filter { !$0.installed }.map(\.id))
        items = list.map { m in
            Item(id: m["id"] as? String ?? "", title: m["title"] as? String ?? "", note: m["setup"] as? String ?? "", license: m["license"] as? String ?? "",
                 state: m["state"] as? String ?? "", page: (m["page"] as? String).flatMap(URL.init), size: m["size"] as? Int ?? 0,
                 received: m["received"] as? Int ?? 0, installed: m["installed"] as? Bool ?? false, error: m["error"] as? String, hint: m["hint"] as? String)
        }
        root = j["root"] as? String ?? ""
        free = j["free"] as? Int ?? 0
        return items.contains { $0.installed && before.contains($0.id) }
    }
    func start(_ id: String, _ server: ServerController) async {
        problem = (await server.modelRequest("/download", ids: [id], post: true))?["error"] as? String
        _ = await refresh(server)
    }
    func cancel(_ id: String, _ server: ServerController) async {
        _ = await server.modelRequest("/cancel", ids: [id], post: true)
        _ = await refresh(server)
    }
}

enum InferenceHardware {
    static let supportsInt8: Bool = {
        guard #available(macOS 26.2, *) else { return false }
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 1 else { return false }
        var bytes = [CChar](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0) == 0 else { return false }
        let chip = String(cString: bytes)
        guard chip.hasPrefix("Apple M"), let gen = Int(chip.dropFirst(7).prefix(while: { $0.isNumber })) else { return false }
        return gen >= 5
    }()
}

struct SetupAssistant: View {
    @EnvironmentObject var server: ServerController
    @StateObject private var models = SetupModels()
    var onClose: () -> Void = {}
    @AppStorage("int8GPU") private var int8GPU = false
    @AppStorage("setupDone") private var setupDone = false

    private func gb(_ n: Int) -> String { String(format: "%.1f GB", Double(n) / 1e9) }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Welcome to ComfyUI-S").font(.title)
            Text("Generate images and videos on your Mac without Python. Start with an image model. SDXL is the smallest option here. When you open a template, the app offers any additional models it needs.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)

            GroupBox {
                HStack(alignment: .top) {
                    Image(systemName: server.modelCount > 0 ? "checkmark.circle.fill" : "magnifyingglass")
                        .foregroundStyle(server.modelCount > 0 ? .green : .secondary)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(server.modelCount < 0 ? "Looking for checkpoints…" :
                             server.modelCount > 0 ? "Checkpoints in Universal Loader: \(server.modelCount)" : "No compatible checkpoints found").bold()
                        Text("Model folders: \(ServerController.allModelFolders.map(\.path).joined(separator: ", "))").font(.caption).foregroundStyle(.secondary)
                            .textSelection(.enabled)
                        if server.modelCount > 0 && !ServerController.modelFolders.isEmpty {
                            Text("The app will use your existing ComfyUI models.").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    SettingsLink { Text("Choose Model Folders…") }
                }
                .padding(4)
            }

            if !setupDone && InferenceHardware.supportsInt8 && !int8GPU {
                GroupBox {
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Recommended for this Mac: 8-bit inference").bold()
                            Text("Run supported models faster without converting files. Fine details may change. Enable 8-bit mode in Settings and apply before downloading models.")
                                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer()
                        SettingsLink { Text("Settings…") }
                    }.padding(4)
                }
            }

            Text("Download a Model").font(.headline)
            Text(models.root.isEmpty ? "Starting the server…" : "Downloads from Hugging Face go to \(models.root) (\(gb(models.free)) free). By downloading a model, you accept its license.")
                .font(.caption).foregroundStyle(.secondary)
            ForEach(models.items) { m in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(m.title).bold()
                        HStack(spacing: 6) {
                            Text("\(m.note) · \(gb(m.size)) · License")
                            if let p = m.page { Link(m.license, destination: p) }
                        }
                        .font(.caption).foregroundStyle(.secondary)
                        if let h = m.hint { Text(h).font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true) }
                        if let e = m.error { Text(e).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
                    }
                    Spacer()
                    if m.installed {
                        Label("Installed", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                    } else if m.busy {
                        ProgressView(value: Double(m.received), total: Double(max(1, m.size))).frame(width: 120)
                        Text(m.state == "checking" ? "Checking…" : m.state == "queued" ? "Queued" : gb(m.received)).font(.caption.monospacedDigit()).frame(width: 60)
                        Button("Cancel") { Task { await models.cancel(m.id, server) } }
                    } else {
                        Button(m.received > 0 ? "Resume" : "Download") { Task { await models.start(m.id, server) } }
                    }
                }
            }
            if let p = models.problem { Text(p).foregroundStyle(.red).font(.callout).fixedSize(horizontal: false, vertical: true) }

            HStack {
                Spacer()
                Button(server.modelCount > 0 ? "Get Started" : models.items.contains(where: \.busy) ? "Continue in Background" : "Later") {
                    setupDone = true
                    onClose()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(24)
        .frame(width: 640)
        .task {
            while !Task.isCancelled {
                if await models.refresh(server) { server.recount() }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }
}

// MARK: - Update check

@MainActor
final class UpdateChecker: ObservableObject {
    static let shared = UpdateChecker()
    @Published var available: (version: String, url: URL)?

    static var currentVersion: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0" }
    static var repo: String { Bundle.main.object(forInfoDictionaryKey: "ComfySwiftUpdateRepo") as? String ?? "" }

    /// Asks GitHub for the latest release at most once a day. Shows a hint only; nothing is installed.
    func check(force: Bool = false) {
        guard !Self.repo.isEmpty else { return }
        let last = UserDefaults.standard.double(forKey: "lastUpdateCheck")
        if !force, Date().timeIntervalSince1970 - last < 86_400 {
            if let v = UserDefaults.standard.string(forKey: "latestVersion"), let u = UserDefaults.standard.url(forKey: "latestURL"),
               Self.isNewer(v, than: Self.currentVersion) { available = (v, u) }
            return
        }
        guard let api = URL(string: "https://api.github.com/repos/\(Self.repo)/releases/latest") else { return }
        Task {
            var req = URLRequest(url: api)
            req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            guard let (data, resp) = try? await URLSession.shared.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200,
                  let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let tag = j["tag_name"] as? String, let page = (j["html_url"] as? String).flatMap(URL.init) else { return }
            let v = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
            UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "lastUpdateCheck")
            UserDefaults.standard.set(v, forKey: "latestVersion")
            UserDefaults.standard.set(page, forKey: "latestURL")
            if Self.isNewer(v, than: Self.currentVersion) { available = (v, page) }
        }
    }

    static func isNewer(_ a: String, than b: String) -> Bool {
        let pa = a.split(separator: ".").map { Int($0) ?? 0 }, pb = b.split(separator: ".").map { Int($0) ?? 0 }
        for i in 0 ..< max(pa.count, pb.count) {
            let x = i < pa.count ? pa[i] : 0, y = i < pb.count ? pb[i] : 0
            if x != y { return x > y }
        }
        return false
    }
}

struct UpdateBanner: View {
    @ObservedObject var checker = UpdateChecker.shared
    @State private var hidden = false
    var body: some View {
        if let a = checker.available, !hidden {
            HStack(spacing: 12) {
                Image(systemName: "arrow.down.circle.fill").foregroundStyle(.blue)
                Text("Version \(a.version) is available. You have \(UpdateChecker.currentVersion).")
                Spacer()
                Link("View on GitHub", destination: a.url)
                Button("Later") { hidden = true }
            }
            .padding(10)
            .background(.blue.opacity(0.10))
        }
    }
}
