import AppKit
import WebKit

/// The local mask editor owns layout, ranges and history. AppKit handles
/// tracking, keyboard input and drawing for the visible sliders.
@MainActor
final class MaskEditorSliders: NSObject, WKScriptMessageHandler {
    private weak var view: WKWebView?
    private var controls: [Int: NSSlider] = [:]

    func attach(to view: WKWebView) {
        self.view = view
        view.configuration.userContentController.add(self, name: "maskEditorSliders")
    }

    func clear() {
        for slider in controls.values { slider.removeFromSuperview() }
        controls.removeAll()
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let view, message.webView === view, message.frameInfo.isMainFrame,
              ["127.0.0.1", "localhost"].contains(message.frameInfo.securityOrigin.host),
              let data = message.body as? [String: Any],
              let items = data["items"] as? [[String: Any]], items.count <= 8,
              let width = data["width"] as? CGFloat, width > 0 else { return }
        let scale = view.bounds.width / width
        var visible = Set<Int>()
        for item in items {
            guard let id = item["id"] as? Int, let label = item["label"] as? String,
                  let rect = item["rect"] as? [CGFloat], rect.count == 4,
                  let min = item["min"] as? Double, let max = item["max"] as? Double, min < max,
                  let value = item["value"] as? Double else { continue }
            let y = view.isFlipped ? rect[1] * scale : view.bounds.height - (rect[1] + rect[3]) * scale
            let frame = NSRect(x: rect[0] * scale, y: y, width: rect[2] * scale, height: rect[3] * scale).integral
            guard frame.width > 0, (12...44).contains(frame.height), view.bounds.intersects(frame) else { continue }
            let slider: NSSlider
            if let existing = controls[id] {
                slider = existing
            } else {
                slider = NSSlider(value: value, minValue: min, maxValue: max, target: self, action: #selector(change(_:)))
                slider.tag = id
                slider.isContinuous = true
                slider.setAccessibilityLabel(label)
                controls[id] = slider
                view.addSubview(slider)
            }
            visible.insert(id)
            slider.frame = frame
            slider.appearance = NSAppearance(named: data["dark"] as? Bool == true ? .darkAqua : .aqua)
            if !slider.isHighlighted { slider.doubleValue = value }
        }
        for (id, slider) in controls where !visible.contains(id) {
            slider.removeFromSuperview()
            controls.removeValue(forKey: id)
        }
    }

    @objc private func change(_ sender: NSSlider) {
        view?.callAsyncJavaScript("window.comfyMaskRangeInput?.(id, value)",
                                  arguments: ["id": sender.tag, "value": sender.doubleValue],
                                  in: nil, in: .page, completionHandler: nil)
    }
}
