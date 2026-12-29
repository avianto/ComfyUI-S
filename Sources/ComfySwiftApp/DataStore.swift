import Foundation
import ComfyStorage

struct StorageIssue: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

enum DataGroup: String, CaseIterable, Identifiable {
    case workflows = "Workflows", session = "Open Tabs and Drafts", logs = "Logs"
    case cache = "Cache", temp = "Temporary Files"
    var id: String { rawValue }
    func urls(in p: AppDataPaths) -> [URL] {
        switch self {
        case .workflows: return [p.workflows]
        case .session: return [p.drafts]
        case .logs: return ["server.log", "server-vorher.log"].map { p.logs.appending(path: $0) }
        case .cache: return [p.thumbnails, p.ane, p.sam2]
        case .temp: return [p.previews, p.video]
        }
    }

    static func sizes(in p: AppDataPaths) -> [DataGroup: Int64] {
        let fm = FileManager.default
        func bytes(_ url: URL) -> Int64 {
            guard let attrs = try? fm.attributesOfItem(atPath: url.path) else { return 0 }
            if attrs[.type] as? FileAttributeType == .typeDirectory {
                let children = (try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)) ?? []
                return children.reduce(0) { $0 + bytes($1) }
            }
            return (attrs[.size] as? NSNumber)?.int64Value ?? 0
        }
        return Dictionary(uniqueKeysWithValues: allCases.map { ($0, $0.urls(in: p).reduce(0) { $0 + bytes($1) }) })
    }
}

/// Input and output are independent of the movable app data and of the model library.
struct MediaFolders {
    let input: URL
    let output: URL
    private let shared: URL

    init(home: URL, appSupport: URL, defaults: UserDefaults) {
        let root = home.appending(path: "ComfyUI-Shared")
        shared = root
        func resolve(_ name: String) -> URL {
            if let path = defaults.string(forKey: name + "Dir"), !path.isEmpty {
                return URL(fileURLWithPath: path, isDirectory: true)
            }
            // Older versions used these folders without saving a preference. Keep relative workflow paths valid.
            let previous = appSupport.appending(path: "data/" + name)
            if FileManager.default.fileExists(atPath: previous.path) { return previous }
            return root.appending(path: name)
        }
        input = resolve("input")
        output = resolve("output")
    }

    /// Show a startup error if a file or permissions block the new defaults.
    /// Never create a shared folder just because a custom location was selected.
    func prepareSharedFolders() throws {
        for folder in [input, output] where folder.deletingLastPathComponent().path == shared.path {
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            } catch {
                throw StorageIssue("Could not open or create the shared folder. Check the path in Settings.\n" + folder.path + "\n" + error.localizedDescription)
            }
        }
    }
}

/// A volume name is not an identity. A missing or replaced disk must never get a new, empty store.
struct DataStore {
    private let fm = FileManager.default
    let standard: URL
    let oldLogs: URL
    let oldCache: URL
    let defaults: UserDefaults
    private let key = "appDataLocation"
    private var location: [String: String]? { defaults.dictionary(forKey: key) as? [String: String] }
    var paths: AppDataPaths {
        AppDataPaths(root: location?["path"].map { URL(fileURLWithPath: $0, isDirectory: true) } ?? standard)
    }
    private func marker(_ p: AppDataPaths) -> URL { p.root.appending(path: ".comfyui-s-id") }

    private func remember(_ p: AppDataPaths, _ id: String) throws {
        let prior = defaults.object(forKey: key)
        defaults.set(["path": p.root.path, "id": id], forKey: key)
        guard defaults.synchronize(), location?["id"] == id else {
            defaults.set(prior, forKey: key)
            throw StorageIssue("Could not save the new location.")
        }
    }

    private func exists(_ u: URL) -> Bool { fm.fileExists(atPath: u.path) }
    private func checkDirectory(_ url: URL) throws {
        let values = try url.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey])
        guard values.isDirectory == true, values.isSymbolicLink != true, fm.isWritableFile(atPath: url.path) else {
            throw StorageIssue("This folder is read-only or is a symbolic link.\n\(url.path)")
        }
    }

    func verify(_ p: AppDataPaths) throws {
        guard let id = location?["id"], (try? String(contentsOf: marker(p), encoding: .utf8)) == id else {
            throw StorageIssue("App data folder not found. Connect the correct drive and restart the server.\n\(p.root.path)")
        }
        try checkDirectory(p.root)
        for dir in p.folders + p.disposable where exists(dir) { try checkDirectory(dir) }
    }

    private func createLayout(_ p: AppDataPaths) throws {
        for file in [p.drafts, p.logs.appending(path: "server.log"), p.logs.appending(path: "server-vorher.log")] where exists(file) {
            guard try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw StorageIssue("Expected a regular file here.\n\(file.path)")
            }
        }
        for dir in p.folders + p.disposable {
            if !exists(dir) { try fm.createDirectory(at: dir, withIntermediateDirectories: false) }
            try checkDirectory(dir)
        }
        for var dir in [p.cache, p.temp] {
            var flags = URLResourceValues()
            flags.isExcludedFromBackup = true
            try? dir.setResourceValues(flags)
        }
    }

    /// The previous layout lived on the same volume. Move whole directories without rewriting JSON.
    /// Each successful move removes its own source, so a partially completed upgrade can be resumed.
    func prepare() throws {
        let p = paths
        if defaults.object(forKey: key) != nil {
            try verify(p)
            try createLayout(p)
            return
        }
        try fm.createDirectory(at: standard, withIntermediateDirectories: true)
        try checkDirectory(standard)
        let oldData = standard.appending(path: "data")
        let user = oldData.appending(path: "user/default")
        let legacy = user.appending(path: "comfyswift")
        var changes: [(URL, URL)] = [
            (user.appending(path: "workflows"), p.workflows),
            (legacy.appending(path: "storage.json"), p.drafts),
            (oldData.appending(path: "temp"), p.previews),
            (oldCache.appending(path: "thumbnails-v1"), p.thumbnails),
            (oldCache.appending(path: "ane"), p.ane),
            (oldCache.appending(path: "sam2"), p.sam2)
        ]
        for file in ["server.log", "server-vorher.log"] {
            changes.append((oldLogs.appending(path: file), p.logs.appending(path: file)))
        }
        if exists(user) {
            for file in try fm.contentsOfDirectory(at: user, includingPropertiesForKeys: nil)
            where !["workflows", "comfyswift", ".DS_Store"].contains(file.lastPathComponent) {
                changes.append((file, p.session.appending(path: file.lastPathComponent)))
            }
        }
        if exists(legacy) {
            for file in try fm.contentsOfDirectory(at: legacy, includingPropertiesForKeys: nil)
            where !["storage.json", ".DS_Store"].contains(file.lastPathComponent) {
                changes.append((file, p.session.appending(path: "comfyswift/" + file.lastPathComponent)))
            }
        }
        let moves = changes.filter { exists($0.0) }
        for folder in [oldData, user.deletingLastPathComponent(), user, legacy, oldCache, oldLogs] + p.folders where exists(folder) {
            try checkDirectory(folder)
        }
        var taken = Set<String>()
        for (src, dest) in moves {
            guard !exists(dest), taken.insert(dest.path.lowercased()).inserted,
                  try src.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true else {
                throw StorageIssue("Moving these files would overwrite a file or follow a symbolic link. Check \(src.path) and \(dest.path).")
            }
        }
        for (src, dest) in moves {
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.moveItem(at: src, to: dest)
        }
        try createLayout(p)
        let id = UUID().uuidString
        try id.write(to: marker(p), atomically: true, encoding: .utf8)
        try remember(p, id)
        for dir in [legacy, user, user.deletingLastPathComponent(), oldLogs, oldCache] {
            // rmdir only succeeds for an empty directory.
            if let names = try? fm.contentsOfDirectory(atPath: dir.path), names == [".DS_Store"] {
                try? fm.removeItem(at: dir.appending(path: ".DS_Store"))
            }
            _ = rmdir(dir.path)
        }
    }

    func checkMedia(_ folders: [URL], in destination: AppDataPaths? = nil) throws {
        let data = destination ?? paths
        for folder in folders {
            let media = folder.resolvingSymlinksInPath().standardizedFileURL.pathComponents
            for dir in data.folders {
                let app = dir.resolvingSymlinksInPath().standardizedFileURL.pathComponents
                if media.starts(with: app) || app.starts(with: media) {
                    throw StorageIssue("Choose separate input, output and model folders outside the app data folders. Check \(folder.path).")
                }
            }
        }
    }

    func clear(_ groups: [DataGroup]) throws {
        let p = paths
        try verify(p)
        try createLayout(p)
        for group in groups where group != .workflows {
            for url in group.urls(in: p) where exists(url) { try fm.removeItem(at: url) }
        }
        try createLayout(p)
    }

    /// Compare all ordinary files byte for byte, including nested workflows and empty folders.
    private func identical(_ a: URL, _ b: URL) throws -> Bool {
        let kind = try fm.attributesOfItem(atPath: a.path)[.type] as? FileAttributeType
        guard kind == (try fm.attributesOfItem(atPath: b.path)[.type] as? FileAttributeType) else { return false }
        if kind == .typeRegular { return fm.contentsEqual(atPath: a.path, andPath: b.path) }
        guard kind == .typeDirectory else { return false }
        let names = try fm.contentsOfDirectory(atPath: a.path).sorted()
        guard names == (try fm.contentsOfDirectory(atPath: b.path).sorted()) else { return false }
        return try names.allSatisfy { try identical(a.appending(path: $0), b.appending(path: $0)) }
    }

    func validateDestination(_ target: URL, protected: [URL]) throws {
        try verify(paths)
        try checkMedia(protected)
        try checkDirectory(target)
        let dest = target.resolvingSymlinksInPath().standardizedFileURL
        let home = standard.resolvingSymlinksInPath().standardizedFileURL
        let isDefault = dest.path == home.path
        if isDefault {
            try checkMedia(protected, in: AppDataPaths(root: dest))
        }
        for other in [paths.root] + protected {
            let path = other.resolvingSymlinksInPath().standardizedFileURL
            let inside = dest.pathComponents.starts(with: path.pathComponents)
            let contains = path.pathComponents.starts(with: dest.pathComponents)
            if inside || (contains && !isDefault) {
                throw StorageIssue("Choose a separate folder outside the current app data, image and model folders.")
            }
        }
        let entries = try fm.contentsOfDirectory(atPath: dest.path).filter { $0 != ".DS_Store" }
        guard entries.isEmpty || (isDefault && entries.allSatisfy { ["models", "data"].contains($0) }) else {
            throw StorageIssue("Choose an empty folder. Existing files will be preserved.")
        }
    }

    /// Called off the main thread with the server stopped. Publish the choice only after a complete copy.
    func relocate(to target: URL, protected: [URL]) throws -> Bool {
        try validateDestination(target, protected: protected)
        let old = paths, new = AppDataPaths(root: target)
        let id = UUID().uuidString
        let stage = target.appending(path: ".transfer-" + id)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        var published: [URL] = []
        do {
            for src in old.folders {
                let copy = stage.appending(path: src.lastPathComponent)
                try fm.copyItem(at: src, to: copy)
                guard try identical(src, copy) else { throw StorageIssue("The copy of \(src.lastPathComponent) is incomplete. The original folder is still in use.") }
            }
            for dest in new.folders {
                try fm.moveItem(at: stage.appending(path: dest.lastPathComponent), to: dest)
                published.append(dest)
            }
            try createLayout(new)
            try Data(id.utf8).write(to: marker(new), options: .withoutOverwriting)
            published.append(marker(new))
            try verify(old)
            try remember(new, id)
        } catch {
            for dest in published.reversed() { try? fm.removeItem(at: dest) }
            throw error
        }
        // Never remove the enclosing folder, which can also hold models, input and output.
        do {
            try verify(new)
            for (src, dest) in zip(old.folders, new.folders) {
                guard try identical(src, dest) else { return false }
            }
            for src in old.folders { try fm.removeItem(at: src) }
            try fm.removeItem(at: marker(old))
            return true
        } catch { return false }
    }
}
