import Foundation

/// Only the bundled server receives this setting. Standalone servers keep their --data layout.
public struct AppDataPaths: Sendable, Equatable {
    public static let environmentKey = "COMFYSWIFT_APP_DATA"
    public static let server = ProcessInfo.processInfo.environment[environmentKey].map {
        AppDataPaths(root: URL(fileURLWithPath: $0, isDirectory: true))
    }

    public let root: URL
    public init(root: URL) { self.root = root.standardizedFileURL }
    public var workflows: URL { root.appending(path: "workflows") }
    public var session: URL { root.appending(path: "session") }
    public var drafts: URL { session.appending(path: "storage.json") }
    public var logs: URL { root.appending(path: "logs") }
    public var cache: URL { root.appending(path: "cache") }
    public var thumbnails: URL { cache.appending(path: "thumbnails") }
    public var ane: URL { cache.appending(path: "ane") }
    public var sam2: URL { cache.appending(path: "sam2") }
    public var temp: URL { root.appending(path: "temp") }
    public var previews: URL { temp.appending(path: "previews") }
    public var video: URL { temp.appending(path: "video") }
    public var folders: [URL] { [workflows, session, logs, cache, temp] }
    public var disposable: [URL] { [thumbnails, ane, sam2, previews, video] }
}
