import SwiftUI
import WebKit
import UniformTypeIdentifiers
import ModelConversion

@MainActor
final class ConverterController: ObservableObject {
    static let shared = ConverterController()
    private var window: NSWindow?
    @Published var source: URL?
    @Published private(set) var family: CheckpointConversion.Family?
    @Published var adapter: URL?
    @Published var folder: URL?
    @Published var strength = 1.0
    @Published var format = CheckpointConversion.Format.full
    @Published var filename = ""
    @Published private(set) var progress = 0.0
    @Published private(set) var message = ""
    @Published private(set) var problem = ""
    @Published private(set) var result: URL?
    @Published private(set) var plan: CheckpointConversion?
    @Published private(set) var freeBytes: Int?
    @Published private(set) var checking = false
    @Published private(set) var running = false
    @Published private(set) var cancelling = false
    private var check: Task<Void,Never>?
    private var worker: Task<Void,Error>?
    private var customName = false

    func show() {
        if window == nil {
            let w = NSWindow(contentViewController: NSHostingController(rootView: ConverterView(controller: self)))
            w.title = "Model Converter"
            w.styleMask = [.titled,.closable,.miniaturizable]
            w.isReleasedWhenClosed = false
            w.center()
            window = w
        }
        window?.makeKeyAndOrderFront(nil)
    }

    private var modelDirs: [URL] {
        ServerController.allModelFolders.map { $0.appending(path: "diffusion_models") }
    }

    func choose(_ kind: String) {
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true
        picker.canChooseFiles = kind != "folder"
        picker.canCreateDirectories = kind == "folder"
        picker.allowsMultipleSelection = false
        if picker.canChooseFiles {
            let ext = kind == "source" ? "sdmlx" : "sdmlxpatch"
            picker.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data,
                                          UTType(filenameExtension: ext, conformingTo: .directory) ?? .directory]
        }
        switch kind {
        case "folder":
            picker.title = "Save converted model in"
            picker.directoryURL = folder
        case "source":
            picker.title = "Choose BF16 weights or a MOSS Image FP16 checkpoint"
            picker.directoryURL = source?.deletingLastPathComponent() ?? modelDirs.first
        default:
            picker.title = family.map { "Choose a LoRA for " + $0.rawValue } ?? "Choose a LoRA"
            picker.directoryURL = adapter?.deletingLastPathComponent() ?? ServerController.lorasDir
        }
        guard picker.runModal() == .OK, var url = picker.url else { return }
        if kind != "folder", url.hasDirectoryPath {
            let item: URL
            if kind == "source", url.pathExtension.lowercased() == "sdmlx" {
                item = url.appending(path: "transformer/model.safetensors")
            } else if kind == "adapter", url.pathExtension.lowercased() == "sdmlxpatch" {
                item = url.appending(path: "patch.safetensors")
            } else {
                showSelectionError("Choose a .safetensors file or a compatible model package.")
                return
            }
            guard FileManager.default.fileExists(atPath: item.path) else {
                showSelectionError("Open this folder and select the .safetensors file.")
                return
            }
            url = item
        }
        switch kind {
        case "folder": folder = url
        case "source":
            if source != nil && source != url {
                adapter = nil
                strength = 1
                format = .full
            }
            family = nil
            filename = ""
            source = url
            let parent = url.deletingLastPathComponent()
            let package = parent.deletingLastPathComponent()
            if parent.lastPathComponent == "transformer", package.pathExtension.lowercased() == "sdmlx" {
                // Leave the managed package intact and prefer the same model library.
                let models = modelDirs.first {
                    package.standardizedFileURL.path.hasPrefix($0.deletingLastPathComponent().standardizedFileURL.path + "/")
                } ?? modelDirs.first
                folder = models ?? package.deletingLastPathComponent()
            } else {
                folder = parent
            }
            customName = false
        default: adapter = url
        }
        prepare()
    }

    private func showSelectionError(_ message: String) {
        let alert = NSAlert()
        alert.messageText = message
        alert.runModal()
    }

    func removeAdapter() {
        adapter = nil
        if format == .bf16 { format = .full }
        prepare()
    }

    func prepare() {
        check?.cancel()
        result = nil; problem = ""; message = ""; plan = nil; freeBytes = nil
        checking = false
        if source == nil { filename = "" }
        guard let source, folder != nil, !running else { return }
        checking = true
        let lora = adapter, value = Float(strength), mode = format
        check = Task {
            do {
                try await Task.sleep(for: .milliseconds(200))
                if family == nil {
                    let detected = try await Task.detached(priority: .userInitiated) {
                        try CheckpointConversion.detect(source)
                    }.value
                    guard !Task.isCancelled else { return }
                    family = detected
                    if source.deletingLastPathComponent().deletingLastPathComponent().pathExtension.lowercased() == "sdmlx",
                       let root = self.folder, modelDirs.contains(root), detected == .moss || detected == .qwen21 {
                        let preferred = root.appending(path: detected == .qwen21 ? "Qwen 2.1" : "Moss")
                        if (try? preferred.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                            self.folder = preferred
                        }
                    }
                }
                guard let folder else { checking = false; return }
                let (prepared, free) = try await Task.detached(priority: .userInitiated) {
                    let p = try CheckpointConversion(source: source, lora: lora, strength: value, format: mode)
                    return (p, try CheckpointConversion.available(in: folder))
                }.value
                guard !Task.isCancelled else { return }
                family = prepared.family
                plan = prepared; freeBytes = free
                if !customName { filename = String(prepared.suggestedName.dropLast(".safetensors".count)) }
                validate()
            } catch {
                guard !Task.isCancelled else { return }
                problem = error.localizedDescription
            }
            checking = false
        }
    }

    func rename(_ name: String) {
        filename = name
        customName = !name.isEmpty
        result = nil; message = ""
        validate()
    }

    var destination: URL? {
        let text = filename.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !text.contains("/"), !text.contains(":"), !text.contains("\0") else { return nil }
        return folder?.appendingPathComponent(text.lowercased().hasSuffix(".safetensors") ? text : text + ".safetensors")
    }

    var indexed: Bool {
        guard let dest = destination?.resolvingSymlinksInPath() else { return false }
        return modelDirs.contains { dest.path.hasPrefix($0.resolvingSymlinksInPath().path + "/") }
    }

    private func validate() {
        guard let plan else { return }
        guard let destination else { problem = "Enter a filename without path separators."; return }
        do { try plan.validateDestination(destination); problem = "" }
        catch { problem = error.localizedDescription }
    }

    func start() {
        guard let plan, let destination, !running, !checking, problem.isEmpty else { return }
        running = true; cancelling = false; result = nil; progress = 0; message = ""
        let work = Task.detached(priority: .utility) { [weak self] in
            try plan.run(to: destination) { fraction in
                Task { @MainActor [weak self] in self?.progress = fraction }
            }
        }
        worker = work
        Task {
            defer { running = false; cancelling = false; worker = nil }
            do {
                try await work.value
                result = destination
                freeBytes = try? CheckpointConversion.available(in: destination.deletingLastPathComponent())
                let server = ServerController.shared
                message = adapter == nil ? "Conversion complete." : "LoRA merged. Leave it out of the workflow."
                if indexed {
                    // The canvas refresh already scans all model folders.
                    var refreshed = false
                    if let view = WebSession.localView {
                        refreshed = (try? await view.callAsyncJavaScript(
                            "const {app} = await import('/scripts/app.js'); await app.refreshComboInNodes(); return true;",
                            contentWorld: .page)) as? Bool == true
                    }
                    if !refreshed { _ = await server.modelRequest("/refresh", ids: [], post: true) }
                    server.recount()
                }
            } catch is CancellationError {
                message = "Conversion cancelled."
            } catch { problem = error.localizedDescription }
        }
    }

    func cancel() { cancelling = true; worker?.cancel() }
    func stopForQuit() async { cancel(); _ = await worker?.result }
}

struct ConverterView: View {
    @ObservedObject var controller: ConverterController
    private typealias Format = CheckpointConversion.Format

    private func picker(_ label: String, _ url: URL?, _ empty: String, _ kind: String) -> some View {
        LabeledContent(label) {
            HStack(spacing: 7) {
                Text(url.map { selection in
                    if kind == "folder" { return selection.path }
                    let parent = selection.deletingLastPathComponent()
                    if parent.pathExtension == "sdmlxpatch" { return parent.lastPathComponent }
                    let package = parent.deletingLastPathComponent()
                    return package.pathExtension == "sdmlx" ? package.lastPathComponent : selection.lastPathComponent
                } ?? empty)
                    .foregroundStyle(url == nil ? Color.secondary : Color.primary)
                    .lineLimit(1).truncationMode(.middle).help(url?.path ?? empty)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if kind == "adapter", url != nil {
                    Button(action: controller.removeAdapter) { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.plain).foregroundStyle(.secondary).help("Remove LoRA")
                }
                Button("Choose…") { controller.choose(kind) }
            }
        }
    }

    private func gb(_ bytes: Int) -> String { String(format: "%.1f GB", Double(bytes)/1e9) }
    var body: some View {
        let c = controller
        let usesMSE = c.family == .krea || c.family == .moss || c.family == .qwen21
        let formats: [Format] = usesMSE ? [.full, .bf16] : Format.allCases
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "square.stack.3d.up.fill").font(.system(size: 24)).foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 3) {
                    Text(c.family?.rawValue ?? "LTX 2.3, Krea 2, MOSS or Qwen Image 2.1").font(.title2.bold())
                    Text("Choose BF16 or MOSS FP16 weights. The original file stays unchanged.")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            VStack(alignment: .leading, spacing: 12) {
                GroupBox {
                    Form {
                        picker("Checkpoint", c.source, "Select a .safetensors file", "source")
                        picker("Merge LoRA", c.adapter, "None (optional)", "adapter")
                        if c.adapter != nil {
                            LabeledContent("Strength") {
                                HStack(spacing: 10) {
                                    Slider(value: Binding(get: { c.strength }, set: { c.strength = ($0 * 20).rounded() / 20 }),
                                           in: -2...2)
                                    Text(c.strength.formatted(.number.precision(.fractionLength(2))))
                                        .monospacedDigit().frame(width: 42, alignment: .trailing)
                                    Button("Reset") { c.strength = 1 }
                                }
                            }
                            Text(c.plan?.includesQwenTurbo == true ? "Turbo r128 is built in. Use 8 steps, Euler, CFG 1 and no extra speed patch." :
                                 usesMSE ? "The LoRA will be merged before conversion. Use the result without that LoRA." :
                                 "The LoRA will apply to every stage. Keep stage-specific LoRAs separate.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }.padding(10)
                }
                GroupBox {
                    Form {
                        if c.family != nil {
                            Picker("Output format", selection: $controller.format) {
                                ForEach(formats) { mode in
                                    Text(usesMSE && mode == .full ? "INT8 ConvRot · MSE" : mode.rawValue)
                                        .tag(mode).disabled(mode == .bf16 && c.adapter == nil)
                                }
                            }.pickerStyle(.segmented)
                            Text(c.plan?.mossRequantizationRisk == true ? "These weights already match INT8 ConvRot. Another INT8 conversion can erase the LoRA effect. Use the LoRA separately." :
                                 c.format == .bf16 ? "Merge the LoRA and save BF16 weights." :
                                 c.family == .qwen21 ? "Qwen Image 2.1 uses FP32 for the merge before INT8 conversion." :
                                 c.family == .moss ? "Choose an optional LoRA and strength, then convert. MOSS merges in FP32 before INT8 conversion. Load existing INT8 models directly." :
                                 c.family == .krea ? "MSE clipping for 224 image projections. Text fusion stays in BF16." :
                                 c.format == .hq ? "Keeps the first and last two blocks in BF16." :
                                 "Smallest file. Uses INT8 for all 1,344 large projections.")
                                .foregroundStyle(.secondary).font(.caption)
                        }
                        picker("Save in", c.folder, "Same folder as checkpoint", "folder")
                        LabeledContent("Filename") {
                            HStack(spacing: 5) {
                                TextField("Filename", text: Binding(get: { c.filename }, set: c.rename),
                                          prompt: Text("Generated automatically")).labelsHidden()
                                    .disabled(c.source == nil).help(c.filename)
                                if !c.filename.lowercased().hasSuffix(".safetensors") {
                                    Text(".safetensors").foregroundStyle(.secondary)
                                }
                            }
                        }
                        if let plan = c.plan, let space = c.freeBytes {
                            HStack {
                                Text("\(gb(plan.outputBytes)) estimated")
                                Text("·  \(gb(space)) available")
                                if plan.mergedCount > 0 { Text("·  \(plan.mergedCount) layers matched") }
                            }.font(.caption).foregroundStyle(.secondary)
                        }
                    }.padding(10)
                }
            }.disabled(c.running)
            Divider()
            HStack(spacing: 14) {
                if c.running {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(c.cancelling ? "Cancelling…" : "Converting…  \(Int(c.progress * 100))%").monospacedDigit()
                        ProgressView(value: c.progress)
                    }
                    Button("Cancel", action: c.cancel).disabled(c.cancelling)
                } else {
                    if c.checking {
                        ProgressView().controlSize(.small)
                        Text("Checking files…")
                    } else if !c.problem.isEmpty {
                        Text(c.problem).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                    } else if !c.message.isEmpty {
                        Text(c.message).foregroundStyle(.secondary)
                    } else if c.plan != nil && !c.indexed {
                        Text("Save in a configured diffusion_models folder to see the file in the loader.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                    if let file = c.result {
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([file]) }
                    } else {
                        Button(c.adapter == nil ? "Convert" : c.format == .bf16 ? "Merge" : "Merge & Convert", action: c.start)
                            .keyboardShortcut(.defaultAction)
                            .disabled(c.plan == nil || c.checking || !c.problem.isEmpty)
                    }
                }
            }.frame(minHeight: 34)
        }
        .onChange(of: c.format) { c.prepare() }
        .onChange(of: c.strength) { c.prepare() }
        .padding(22).frame(width: 630).fixedSize(horizontal: false, vertical: true)
    }
}
