import SwiftUI
import ComfyStorage

struct DataSettings: View {
    @EnvironmentObject private var server: ServerController
    @State private var sizes: [DataGroup: Int64] = [:]
    @State private var expanded = false
    @State private var result = ""
    @State private var problem: String?
    @State private var action: Action?

    private enum Action: Identifiable {
        case move(URL), clear(DataGroup?)
        var id: String { title }
        var title: String {
            switch self {
            case .move: return "Move app data?"
            case .clear(let group): return group.map { "Clear \($0.rawValue)?" } ?? "Clear history, open tabs and caches?"
            }
        }
        var message: String {
            switch self {
            case .move(let url):
                return "The app will copy your data to \(url.path) and verify the copy before removing the originals. Images and models will stay where they are. The server will restart."
            case .clear(nil), .clear(.session):
                return "You will lose unsaved changes in open tabs. Saved workflows and settings will be kept. The server will restart."
            case .clear:
                return "The app will save your open tabs before restarting the server. Your saved workflows and images will be kept."
            }
        }
    }

    var body: some View {
        let store = ServerController.dataStore
        let paths = store.paths
        Section("App Data Folder") {
            VStack(alignment: .leading, spacing: 8) {
                Text(paths.root.path).textSelection(.enabled).lineLimit(2).truncationMode(.middle)
                HStack {
                    Button("Show in Finder") { NSWorkspace.shared.open(paths.root) }
                    Button("Change…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        panel.canCreateDirectories = true
                        panel.directoryURL = paths.root.deletingLastPathComponent()
                        panel.message = "Choose an empty folder for workflows, sessions, logs and caches."
                        if panel.runModal() == .OK, let url = panel.url { requestMove(url) }
                    }
                    if paths.root.path != store.standard.path {
                        Button("Restore Default Location…") { requestMove(store.standard) }
                    }
                    if server.changingStorage { ProgressView().controlSize(.small) }
                }
                Text("Input, output and model folders stay where they are. Quit the app before disconnecting an external drive.")
                    .font(.caption).foregroundStyle(.secondary)
                if !result.isEmpty { Text(result).font(.caption) }
            }
            DisclosureGroup("Storage Usage and Cleanup", isExpanded: $expanded) {
                ForEach(DataGroup.allCases) { group in
                    HStack {
                        Text(group.rawValue)
                        Spacer()
                        Text(sizes[group].map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "…")
                            .foregroundStyle(.secondary).monospacedDigit()
                        if group == .workflows {
                            Button("Open") { NSWorkspace.shared.open(paths.workflows) }
                        } else {
                            Button("Clear…") { action = .clear(group) }
                        }
                    }
                }
                HStack {
                    Button("Refresh") { refresh() }
                    Spacer()
                    Button("Clear All and Restart…") { action = .clear(nil) }
                }
                Text("Clearing all data here keeps your saved workflows, settings, images and models.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .disabled(server.changingStorage)
        .onChange(of: expanded) { if expanded { refresh() } }
        .onChange(of: server.storageRevision) { refresh() }
        .confirmationDialog(action?.title ?? "", isPresented: Binding(get: { action != nil }, set: { if !$0 { action = nil } }),
                            titleVisibility: .visible, presenting: action) { choice in
            switch choice {
            case .move: Button("Move and Restart") { execute(choice) }
            case .clear: Button("Clear and Restart", role: .destructive) { execute(choice) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { choice in Text(choice.message) }
        .alert("App Data", isPresented: Binding(get: { problem != nil }, set: { if !$0 { problem = nil } })) {
            Button("OK") {}
        } message: { Text(problem ?? "") }
    }

    private func refresh() {
        let p = ServerController.dataStore.paths
        Task {
            let counts = await Task.detached { DataGroup.sizes(in: p) }.value
            if ServerController.dataStore.paths == p { sizes = counts }
        }
    }

    private func requestMove(_ target: URL) {
        do {
            try ServerController.dataStore.validateDestination(target, protected: ServerController.protectedFolders)
            action = .move(target)
        } catch { problem = error.localizedDescription }
    }

    private func execute(_ choice: Action) {
        result = ""
        Task {
            do {
                switch choice {
                case .move(let url): result = try await server.manageStorage(target: url)
                case .clear(let group):
                    result = try await server.manageStorage(clear: group.map { [$0] } ?? [.session, .logs, .cache, .temp])
                }
            } catch { problem = error.localizedDescription }
        }
    }
}
