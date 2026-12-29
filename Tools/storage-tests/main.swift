// Build with Tools/storage-tests/run.sh. The optional argument is a read-only 0.5.4 user/default fixture.
import Foundation
import ComfyStorage

// Either pipe may split a progress marker, a block character or a file name.
let bytes = Data("Model Ä\n\r  50% |██░░|\n  100% |████|\nDone\n".utf8)
for split in 0...bytes.count {
    var stream = ServerLogLines()
    let a = stream.read(bytes.prefix(split))
    let lines = a + stream.read(bytes.dropFirst(split))
    precondition(lines.filter { $0.live }.map { $0.text } == ["  50% |██░░|"])
    precondition(lines.filter { !$0.live }.map { $0.text } == ["Model Ä", "  100% |████|", "Done"])
}
print("PASS server log framing across UTF-8 and progress updates")

let fm = FileManager.default
let token = "comfy-test-" + UUID().uuidString
let base = fm.temporaryDirectory.appending(path: token)
let defaults = UserDefaults(suiteName: token)!
defaults.set(false, forKey: MetadataSettings.pngKey)
MetadataSettings.initializeVideoPreference(defaults)
precondition(defaults.object(forKey: MetadataSettings.mp4Key) as? Bool == false)
defaults.set(true, forKey: MetadataSettings.pngKey)
MetadataSettings.initializeVideoPreference(defaults)
precondition(!defaults.bool(forKey: MetadataSettings.mp4Key))
defaults.removePersistentDomain(forName: token)
MetadataSettings.initializeVideoPreference(defaults)
precondition(defaults.bool(forKey: MetadataSettings.mp4Key))
print("PASS MP4 inherits PNG opt-out once, then remains independent")
let home = base.appending(path: "App Support")
let cache = base.appending(path: "Cache")
let logs = base.appending(path: "Logs")
let remote = base.appending(path: "SSD 2/ComfyUI-S")
let store = DataStore(standard: home, oldLogs: logs, oldCache: cache, defaults: defaults)
let media = ["data/input", "data/output", "models"].map { home.appending(path: $0) }
let legacy = home.appending(path: "data/user/default")
func file(_ url: URL, _ text: String = "test") throws {
    try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(text.utf8).write(to: url, options: .withoutOverwriting)
}
func exists(_ url: URL) -> Bool { fm.fileExists(atPath: url.path) }
func mustFail(_ action: () throws -> Void) {
    do { try action(); fatalError("Expected refusal") } catch { }
}
func verifyCopy(_ p: AppDataPaths) throws {
    let count = (fm.enumerator(at: p.workflows, includingPropertiesForKeys: nil)?.allObjects as? [URL] ?? []).filter { $0.pathExtension == "json" }.count
    if let source = CommandLine.arguments.dropFirst().first {
        for (src, dest) in [("workflows", p.workflows), ("comfyswift/storage.json", p.drafts),
                            ("comfy.settings.json", p.session.appending(path: "comfy.settings.json"))] {
            precondition(fm.contentsEqual(atPath: source + "/" + src, andPath: dest.path))
        }
    }
    precondition(exists(p.drafts) && exists(p.session.appending(path: "comfy.settings.json")))
    precondition(exists(p.logs.appending(path: "server.log")) && exists(p.thumbnails.appending(path: "thumb")))
    precondition(exists(p.previews.appending(path: "img")) && exists(p.sam2.appending(path: "model")))
    print("OK", count, "workflows, settings, session, logs, temp and cache")
}

func checkMediaFolders() throws {
    let user = base.appending(path: "User")
    let shared = user.appending(path: "ComfyUI-Shared")
    let support = user.appending(path: "Library/Application Support/ComfyUI-S")
    func folders() -> MediaFolders { MediaFolders(home: user, appSupport: support, defaults: defaults) }
    let fresh = folders()
    precondition(fresh.input.path == shared.appending(path: "input").path)
    precondition(fresh.output.path == shared.appending(path: "output").path)
    try fresh.prepareSharedFolders()
    precondition(exists(fresh.input) && exists(fresh.output) && !exists(fresh.input.appending(path: "prompts")))
    let existing = fresh.input.appending(path: "my prompts/example.txt")
    try file(existing)
    try fm.removeItem(at: fresh.output)
    try folders().prepareSharedFolders()
    precondition(exists(existing) && exists(fresh.output))
    try fm.removeItem(at: fresh.output)
    try file(fresh.output, "not a directory")
    mustFail { try folders().prepareSharedFolders() }
    precondition(fm.contents(atPath: fresh.output.path) == Data("not a directory".utf8))
    try fm.removeItem(at: fresh.output)
    let external = base.appending(path: "Linked Output")
    try fm.createDirectory(at: external, withIntermediateDirectories: true)
    try fm.createSymbolicLink(at: fresh.output, withDestinationURL: external)
    try folders().prepareSharedFolders()
    precondition((try? fm.destinationOfSymbolicLink(atPath: fresh.output.path)) == external.path)
    let previous = support.appending(path: "data/input")
    try file(previous.appending(path: "old.png"))
    precondition(folders().input.path == previous.path && folders().output.path == fresh.output.path)
    let oldOutput = support.appending(path: "data/output")
    try file(oldOutput.appending(path: "keep.png"))
    precondition(folders().output.path == oldOutput.path)
    try fm.removeItem(at: shared)
    let custom = base.appending(path: "External/Images")
    defaults.set(custom.path, forKey: "inputDir")
    defaults.set(external.path, forKey: "outputDir")
    defer { defaults.removeObject(forKey: "inputDir"); defaults.removeObject(forKey: "outputDir") }
    precondition(folders().input.path == custom.path && folders().output.path == external.path)
    try folders().prepareSharedFolders()
    precondition(!exists(shared))
    print("PASS fresh, shared, partial, legacy and custom media folders")
}

func run() throws {
    defer { try? fm.removeItem(at: base); defaults.removePersistentDomain(forName: token) }
    try checkMediaFolders()
    try fm.createDirectory(at: remote, withIntermediateDirectories: true)
    for folder in media { try file(folder.appending(path: "keep")) }
    if let path = CommandLine.arguments.dropFirst().first {
        try fm.createDirectory(at: legacy.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.copyItem(at: URL(fileURLWithPath: path), to: legacy)
    } else {
        for path in ["workflows/Unterordner/Ä.json", "comfyswift/storage.json", "comfy.settings.json"] {
            try file(legacy.appending(path: path))
        }
    }
    try file(cache.appending(path: "thumbnails-v1/thumb"))
    try file(cache.appending(path: "sam2/model"))
    try file(logs.appending(path: "server.log"))
    try file(home.appending(path: "data/temp/img"))
    try file(store.paths.drafts)
    mustFail { try store.prepare() }
    precondition(exists(legacy.appending(path: "workflows")))
    try fm.removeItem(at: store.paths.drafts)
    try store.prepare()
    try store.prepare()
    try verifyCopy(store.paths)
    mustFail { try store.checkMedia([store.paths.previews]) }
    try store.checkMedia(media)
    let inner = media[0].appending(path: "empty")
    try fm.createDirectory(at: inner, withIntermediateDirectories: false)
    mustFail { try store.validateDestination(inner, protected: media) }
    try file(remote.appending(path: "keep"))
    mustFail { _ = try store.relocate(to: remote, protected: media) }
    try fm.removeItem(at: remote.appending(path: "keep"))
    let first = try store.relocate(to: remote, protected: media)
    precondition(first && !exists(home.appending(path: "workflows")))
    try store.prepare()
    try verifyCopy(store.paths)
    let offline = base.appending(path: "offline")
    try fm.moveItem(at: remote, to: offline)
    mustFail { try store.prepare() }
    precondition(!exists(remote))
    try fm.createDirectory(at: remote, withIntermediateDirectories: false)
    mustFail { try store.prepare() }
    try fm.removeItem(at: remote)
    try fm.moveItem(at: offline, to: remote)
    let back = try store.relocate(to: home, protected: media)
    precondition(back)
    try verifyCopy(store.paths)
    let p = store.paths
    try store.clear([.cache])
    precondition(exists(p.drafts) && !exists(p.sam2.appending(path: "model")))
    try store.clear(DataGroup.allCases)
    precondition(exists(p.workflows) && exists(p.session.appending(path: "comfy.settings.json")) && !exists(p.drafts))
    precondition(media.allSatisfy { exists($0.appending(path: "keep")) })
    precondition(DataGroup.sizes(in: p)[.workflows]! > 0)
    print("OK conflict, nested media protection, move, missing/replaced disk, return, selective cleanup")
}
do { try run() } catch { print(error); exit(1) }
