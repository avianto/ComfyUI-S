import AppKit
import WebKit

/// AppKit can handle Control-Tab as focus traversal before WebKit sees a
/// keydown. Intercept only these two chords in the focused editor window.
@MainActor
final class WorkflowTabShortcuts {
    private var monitor: Any?
    private var pending: Task<Void, Never>?

    init(view: WKWebView) {
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self, weak view] event in
            guard let self, let view, event.keyCode == 48,
                  let window = view.window, event.window === window, window.attachedSheet == nil,
                  let responder = window.firstResponder as? NSView,
                  responder === view || responder.isDescendant(of: view) else { return event }
            let flags = event.modifierFlags.intersection([.control, .shift, .command, .option, .function])
            guard flags == [.control] || flags == [.control, .shift] else { return event }
            if !event.isARepeat { self.cycle(view, backwards: flags.contains(.shift)) }
            return nil
        }
    }

    deinit {
        if let monitor { NSEvent.removeMonitor(monitor) }
    }

    private func cycle(_ view: WKWebView, backwards: Bool) {
        // Wait for the previous activation to finish before looking up the
        // next tab. Comfy owns the tab order, change tracking and view state.
        let previous = pending
        pending = Task { @MainActor [weak view] in
            await previous?.value
            guard let view, view.window != nil else { return }
            _ = try? await view.callAsyncJavaScript("""
                const editor = window.comfyAPI?.app?.app?.extensionManager;
                if (!(editor?.workflow?.openWorkflows?.length > 1)) return;
                if (document.querySelector('dialog[open], [role="dialog"][data-state="open"], .p-dialog-mask, [aria-modal="true"]')) return;
                await editor.command.execute(backwards ? 'Workspace.PreviousOpenedWorkflow' : 'Workspace.NextOpenedWorkflow');
                """, arguments: ["backwards": backwards], contentWorld: .page)
        }
    }
}
