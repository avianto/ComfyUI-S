// What the editor (web view) of the local server keeps, and how it is forgotten.
//
// The local editor runs in a web view whose browser storage lives only in memory: nothing about open tabs, unsaved
// workflow drafts, copied nodes or viewed media is written to ~/Library/WebKit or the WebKit caches. The open tabs
// survive a restart through session/storage.json (written by web/session_restore.js, saved once more on quit and
// put back before the editor starts). Comfy Cloud keeps the normal persistent store, so its sign-in stays.

import AppKit
import WebKit

@MainActor
enum WebSession {
    /// Browser storage of the local editor, shared by all its web views until the app quits or the user cleans up.
    private(set) static var store = WKWebsiteDataStore.nonPersistent()
    /// The local editor currently shown, if any.
    static weak var localView: WKWebView?

    private static let firstWorkflowKey = "firstWorkflowShown"

    /// Whether the ready-made first workflow should still be opened (only on the very first start).
    static var shouldShowFirstWorkflow: Bool { !UserDefaults.standard.bool(forKey: firstWorkflowKey) }
    static func firstWorkflowShown() { UserDefaults.standard.set(true, forKey: firstWorkflowKey) }

    /// At launch: earlier versions kept the local editor's storage on disk. Remove it (the open tabs come back from
    /// storage.json). Whoever used such a version has already seen the first workflow.
    static func launch() {
        let legacy = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Library/WebKit/\(Bundle.main.bundleIdentifier ?? "com.elef4nt.comfyui-s")/WebsiteData/Default")
        if UserDefaults.standard.object(forKey: firstWorkflowKey) == nil, FileManager.default.fileExists(atPath: legacy.path) {
            firstWorkflowShown()
        }
        Task { await removeLocalDiskData() }
    }

    /// Everything the persistent (Comfy Cloud) store holds for the local server: storage, caches, cookies.
    static func removeLocalDiskData() async {
        let store = WKWebsiteDataStore.default()
        let types = WKWebsiteDataStore.allWebsiteDataTypes()
        let records = await store.dataRecords(ofTypes: types)
        let local = records.filter { r in
            let n = r.displayName.lowercased()
            return n == "localhost" || n.hasPrefix("127.") || n == "::1" || n.isEmpty
        }
        if !local.isEmpty { await store.removeData(ofTypes: types, for: local) }
    }

    /// Lets the editor write its open tabs to the server one last time (at most ~2 s).
    static func saveOpenTabs() async {
        guard let view = localView else { return }
        await withTaskGroup(of: Void.self) { group in
            group.addTask { @MainActor in
                _ = try? await view.callAsyncJavaScript("if (window.comfyswiftSaveSession) await window.comfyswiftSaveSession();",
                                                        contentWorld: .page)
            }
            group.addTask { try? await Task.sleep(nanoseconds: 2_000_000_000) }
            await group.next()
            group.cancelAll()
        }
    }

    static func saveBeforeRestart() async throws {
        guard let view = localView else { return }
        let ok = try await view.callAsyncJavaScript(
            "return typeof window.comfyswiftSaveSession === 'function' && await window.comfyswiftSaveSession();",
            contentWorld: .page)
        guard ok as? Bool == true else {
            throw StorageIssue("Could not save your open tabs. Please try again in a moment.")
        }
    }

    static func resetEditor() async {
        store = .nonPersistent()
        await removeLocalDiskData()
    }
}
