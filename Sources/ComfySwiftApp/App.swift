// ComfyUI-S: Mac app around the Swift server. Starts the server, shows the ComfyUI editor in a window,
// and offers Comfy Cloud as a separate mode.

import SwiftUI
import ComfyStorage

@main
struct ComfyUISApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var server = ServerController.shared
    @AppStorage("mode") private var mode = AppMode.local.rawValue

    var body: some Scene {
        WindowGroup("ComfyUI-S") {
            ContentView()
                .environmentObject(server)
                .frame(minWidth: 900, minHeight: 600)
        }
        .commands {
            CommandGroup(after: .appSettings) {
                if !UpdateChecker.repo.isEmpty {
                    Button("Check for Updates") { UpdateChecker.shared.check(force: true) }
                }
                Button("Model Converter…") { ConverterController.shared.show() }
                Button("Restart Server") { server.restart() }
                    .keyboardShortcut("r", modifiers: [.command, .shift])
            }
        }
        Settings {
            SettingsView().environmentObject(server)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Development aid: render the assistant and banners to PNGs and quit (no server, no window).
        if let i = CommandLine.arguments.firstIndex(of: "--render-ui-snapshots"), i + 1 < CommandLine.arguments.count {
            renderSnapshots(to: URL(fileURLWithPath: CommandLine.arguments[i + 1]))
            exit(0)
        }
        MetadataSettings.initializeVideoPreference()
        WebSession.launch()
        ServerController.shared.start()
    }

    @MainActor private func renderSnapshots(to dir: URL) {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        UpdateChecker.shared.available = ("0.5.0", URL(string: "https://github.com")!)
        let views: [(String, AnyView)] = [
            ("setup", AnyView(SetupAssistant().environmentObject(ServerController.shared).background(Color(nsColor: .windowBackgroundColor)))),
            ("banners", AnyView(VStack(spacing: 0) { UpdateBanner(); NoModelBanner().environmentObject(ServerController.shared) }
                .frame(width: 900).background(Color(nsColor: .windowBackgroundColor)))),
        ]
        for (name, view) in views {
            let r = ImageRenderer(content: view)
            r.scale = 2
            if let img = r.nsImage, let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
               let png = rep.representation(using: .png, properties: [:]) {
                try? png.write(to: dir.appending(path: "\(name).png"))
            }
        }
    }
    // An open sheet (e.g. the setup assistant) would otherwise block quitting. The editor saves its open tabs once
    // more, since its browser storage is not kept on disk.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if ServerController.shared.changingStorage { return .terminateCancel }
        let converting = ConverterController.shared.running
        if converting {
            let alert = NSAlert()
            alert.messageText = "Cancel conversion and quit?"
            alert.informativeText = "The unfinished file will be discarded. Your original files will stay unchanged."
            alert.addButton(withTitle: "Keep Converting")
            alert.addButton(withTitle: "Cancel and Quit")
            if alert.runModal() != .alertSecondButtonReturn { return .terminateCancel }
        }
        for w in NSApp.windows { if let sheet = w.attachedSheet { w.endSheet(sheet) } }
        guard converting || WebSession.localView != nil else { return .terminateNow }
        Task { @MainActor in
            if converting { await ConverterController.shared.stopForQuit() }
            await WebSession.saveOpenTabs()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) {
        ServerController.shared.stop()
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

enum AppMode: String, CaseIterable, Identifiable {
    // The raw value is a persisted identifier from earlier releases.
    case local = "Lokal (Swift)"
    case cloud = "Comfy Cloud"
    var id: String { rawValue }
    var label: String { self == .local ? "Local (Swift)" : "Comfy Cloud" }
}
