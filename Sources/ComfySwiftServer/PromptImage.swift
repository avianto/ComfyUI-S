// Prompts saved in a ComfyUI image (SDMLX prompt_image.py): reads the API "prompt" graph, else the UI "workflow",
// follows links through Load Prompt slots, primitives, reroutes, switches and SaveText to the literal text, and
// ranks the texts that feed a sampler's positive input first. The graph is only read, never executed.

import Foundation

enum PromptImage {
    static let slots: [String: (String, Int)] = ["SDMLX_LoadPrompt": ("prompt", 10), "SDMLX_PromptSlotSwitcher": ("slot", 5)]
    static let encoders: [String: [String]] = [
        "CLIPTextEncode": ["text"], "SDMLX_CLIPTextEncode": ["text"],
        "CLIPTextEncodeSDXL": ["width", "height", "crop_w", "crop_h", "target_width", "target_height", "text_g", "text_l"],
        "CLIPTextEncodeSDXLRefiner": ["ascore", "width", "height", "text"],
        "SDMLX_CLIPTextEncodeFlux": ["clip_l", "t5xxl", "guidance"],
        "SDMLXMSRPrompt": ["global_prompt", "local_prompt"],
        "CLIPTextEncodeFlux": ["clip_l", "t5xxl", "guidance"],
        "CLIPTextEncodeSD3": ["clip_l", "clip_g", "t5xxl", "empty_padding"],
    ]
    static let textFields = ["text", "text_g", "text_l", "clip_l", "clip_g", "t5xxl"]
    static let promptFields = ["positive", "negative", "positive_prompt", "negative_prompt", "global_prompt", "local_prompt", "prompt"]
    static let primitives: Set<String> = ["PrimitiveNode", "PrimitiveString", "PrimitiveStringMultiline", "String Literal"]
    static let switchFields = ["ComfySwitchNode": "switch", "Switch any [Crystools]": "boolean",
                               "Switch string [Crystools]": "boolean", "Switch conditioning [Crystools]": "boolean"]
    static let paired: Set<String> = ["ControlNetApplyAdvanced", "InpaintModelConditioning"]

    typealias Node = (cls: String, inputs: [String: Any], title: String)

    static func link(_ v: Any?) -> (String, Int)? {
        guard let a = v as? [Any], a.count == 2 else { return nil }
        let key: String
        if let s = a[0] as? String { key = s } else if let n = a[0] as? NSNumber, !n.isBool { key = n.stringValue } else { return nil }
        guard let n = a[1] as? NSNumber, !n.isBool, CFNumberIsFloatType(n) == false else { return nil }
        return (key, n.intValue)
    }

    /// LiteGraph workflow -> API-like graph (widget values by name, links as [source, slot])
    static func workflowGraph(_ wf: [String: Any]) -> [String: Node] {
        var links: [Int: [Any]] = [:]
        for l in wf["links"] as? [Any] ?? [] {
            if let a = l as? [Any], a.count >= 3, let id = (a[0] as? NSNumber)?.intValue, let src = a[1] as? NSNumber, let slot = a[2] as? NSNumber {
                links[id] = [src.stringValue, slot]
            } else if let d = l as? [String: Any], let id = (d["id"] as? NSNumber)?.intValue, let src = d["origin_id"] as? NSNumber {
                links[id] = [src.stringValue, (d["origin_slot"] as? NSNumber) ?? 0]
            }
        }
        var graph: [String: Node] = [:]
        for case let node as [String: Any] in wf["nodes"] as? [Any] ?? [] {
            if let mode = (node["mode"] as? NSNumber)?.intValue, mode == 2 || mode == 4 { continue }
            let kind = node["type"] as? String ?? ""
            let pins = (node["inputs"] as? [Any] ?? []).compactMap { $0 as? [String: Any] }
            var names: [String] = pins.filter { $0["widget"] != nil }.compactMap { $0["name"] as? String }
            if let (sel, count) = slots[kind] { names = [sel] + (1 ... count).map { "prompt_\($0)" } }
            else if let e = encoders[kind] { names = e }
            else if primitives.contains(kind) { names = ["value"] }
            else if let f = switchFields[kind] { names = [f] }
            else if kind == "SaveText" { names = ["filename_prefix", "format"] }
            var inputs: [String: Any] = [:]
            if let values = node["widgets_values"] as? [Any] { for (n, v) in zip(names, values) { inputs[n] = v } }
            else if let values = node["widgets_values"] as? [String: Any] { inputs = values }
            if let named = node["widgets_values_named"] as? [String: Any] { for (k, v) in named { inputs[k] = v } }
            for pin in pins {
                if let id = (pin["link"] as? NSNumber)?.intValue, let name = pin["name"] as? String { inputs[name] = links[id] ?? NSNull() }
            }
            let id = (node["id"] as? NSNumber)?.stringValue ?? "\(node["id"] ?? "")"
            graph[id] = (kind, inputs, node["title"] as? String ?? kind)
        }
        return graph
    }

    static func apiGraph(_ p: [String: Any]) -> [String: Node] {
        var g: [String: Node] = [:]
        for (k, v) in p {
            guard let n = v as? [String: Any], let inputs = n["inputs"] as? [String: Any] else { continue }
            let cls = n["class_type"] as? String ?? ""
            g[k] = (cls, inputs, (n["_meta"] as? [String: Any])?["title"] as? String ?? cls)
        }
        return g
    }

    static func selectedSlot(_ n: Node, _ nodes: [String: Node] = [:]) -> Any? {
        guard let (sel, count) = slots[n.cls] else { return nil }
        var raw = n.inputs[sel]
        // Load Prompt: a connected prompt_number wins; it is followed to a literal number (Int node, primitive,
        // reroute, switch); 0 means the menu's choice. A number that only exists at run time leaves the slot unknown.
        if n.cls == "SDMLX_LoadPrompt", let wire = n.inputs["prompt_number"], !(wire is NSNull) {
            raw = wire
            var seen = Set<String>()
            while let (key, port) = link(raw), port == 0, seen.insert(key).inserted, let src = nodes[key] {
                if src.cls == "PrimitiveInt" || primitives.contains(src.cls) { raw = src.inputs["value"] }
                else if src.cls == "Reroute" { raw = src.inputs.values.first }
                else if switchFields[src.cls] != nil { raw = switchInput(src, nodes) }
                else { return nil }
            }
            if link(raw) != nil { return nil }
            if ((raw as? NSNumber).map { $0.intValue } ?? (raw as? String).flatMap { Int($0) }) == 0 { raw = n.inputs[sel] }  // 0 = menu
        }
        let slot = (raw as? NSNumber).map { $0.stringValue } ?? (raw as? String) ?? ""
        guard let i = Int(slot), (1 ... count).contains(i) else { return nil }
        return n.inputs["prompt_\(i)"]
    }

    static func switchInput(_ n: Node, _ nodes: [String: Node]) -> Any? {
        guard let field = switchFields[n.cls] else { return nil }
        var flag = n.inputs[field]
        var visited = Set<String>()
        while let e = link(flag), e.1 == 0, !visited.contains(e.0) {
            visited.insert(e.0)
            guard let src = nodes[e.0] else { break }
            if src.cls == "PrimitiveBoolean" || src.cls == "PrimitiveNode" { flag = src.inputs["value"] }
            else if src.cls == "Reroute" { flag = src.inputs.values.first }
            else { break }
        }
        if let b = flag as? NSNumber, b.isBool { return n.inputs[b.boolValue ? "on_true" : "on_false"] }
        if let b = flag as? Bool { return n.inputs[b ? "on_true" : "on_false"] }
        return nil
    }

    /// for each node feeding a sampler's positive / negative input (through switches, reroutes, paired conditioning)
    static func conditioningRoles(_ nodes: [String: Node], samplers: Set<String>) -> [String: [String]] {
        var roles: [String: [String]] = [:]
        for key in samplers {
            guard let node = nodes[key] else { continue }
            for field in ["positive", "negative"] {
                let pin = node.cls == "BasicGuider" && field == "positive" ? "conditioning" : field
                var todo: [(String, Int)?] = [link(node.inputs[pin])]
                var visited = Set<String>()
                while let item = todo.popLast() {
                    guard let (source, port) = item, !visited.contains("\(source):\(port)"), let up = nodes[source] else { continue }
                    visited.insert("\(source):\(port)")
                    if paired.contains(up.cls) {
                        if port == 0 || port == 1 { todo.append(link(up.inputs[port == 0 ? "positive" : "negative"])) }
                    } else if switchFields[up.cls] != nil {
                        todo.append(link(switchInput(up, nodes)))
                    } else if up.cls == "Reroute" {
                        todo += up.inputs.values.map { link($0) }
                    } else if up.cls != "ConditioningZeroOut" {
                        if !(roles[source] ?? []).contains(field) { roles[source, default: []].append(field) }
                        todo += up.inputs.filter { $0.key.hasPrefix("conditioning") }.map { link($0.value) }
                    }
                }
            }
        }
        return roles
    }

    /// The text-encode nodes that feed the positive input of the samplers behind `sink` (a SaveImage node).
    static func positiveSources(_ nodes: [String: Node], sink: String) -> [String] {
        var visited = Set<String>(), todo = [sink]
        while let k = todo.popLast() {
            guard !visited.contains(k), let n = nodes[k] else { continue }
            visited.insert(k)
            let values: [Any?] = switchFields[n.cls] != nil ? [switchInput(n, nodes)] : Array(n.inputs.values)
            for v in values { if let e = link(v) { todo.append(e.0) } }
        }
        var samplers = Set(visited.filter { k in let c = nodes[k]!.cls.lowercased(); return c.contains("sampler") || c.contains("guider") })
        if samplers.isEmpty { samplers = Set(visited.filter { nodes[$0]!.inputs["positive"] != nil && !paired.contains(nodes[$0]!.cls) }) }
        let roles = conditioningRoles(nodes, samplers: samplers)
        return roles.filter { $0.value.contains("positive") }.map(\.key).sorted { (Int($0) ?? .max, $0) < (Int($1) ?? .max, $1) }
    }

    static func choices(_ nodes: [String: Node], imagePath: String?) -> (positive: [JSON], others: [JSON]) {
        func literal(_ v0: Any?) -> String? {
            var value = v0
            var seen = Set<String>()
            while let (key, port) = link(value), !seen.contains("\(key):\(port)") {
                seen.insert("\(key):\(port)")
                guard port == 0, let node = nodes[key] else { return nil }
                if slots[node.cls] != nil { value = selectedSlot(node, nodes) }
                else if primitives.contains(node.cls) { value = node.inputs["value"] ?? node.inputs["text"] }
                else if node.cls == "Reroute" { value = node.inputs.values.first }
                else if switchFields[node.cls] != nil { value = switchInput(node, nodes) }
                else if node.cls == "SaveText" { value = node.inputs["text"] }
                else { return nil }
            }
            guard let s = value as? String, !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
            return s
        }
        // samplers on the path to the image output, and which conditioning role each text node plays
        var sinks = nodes.filter { saveImageClasses.contains($0.value.cls) }.map(\.key)
        if let imagePath, sinks.count > 1 {
            let matching = sinks.filter { k in
                guard let prefix = nodes[k]?.inputs["filename_prefix"] as? String else { return false }
                return imagePath.range(of: "^" + NSRegularExpression.escapedPattern(for: prefix) + "_[0-9]+_\\.png$", options: .regularExpression) != nil
            }
            if !matching.isEmpty { sinks = matching }
        }
        func ancestors(_ sink: String) -> Set<String> {
            var visited = Set<String>(), todo = [sink]
            while let k = todo.popLast() {
                guard !visited.contains(k), let n = nodes[k] else { continue }
                visited.insert(k)
                let values: [Any?] = switchFields[n.cls] != nil ? [switchInput(n, nodes)] : Array(n.inputs.values)
                for v in values { if let e = link(v) { todo.append(e.0) } }
            }
            return visited
        }
        var active = Set(nodes.keys)
        if !sinks.isEmpty {
            active = ancestors(sinks[0])
            for k in sinks.dropFirst() { active.formIntersection(ancestors(k)) }
        }
        var samplers = Set(active.filter { k in let c = nodes[k]!.cls.lowercased(); return c.contains("sampler") || c.contains("guider") })
        if samplers.isEmpty { samplers = Set(active.filter { nodes[$0]!.inputs["positive"] != nil && !paired.contains(nodes[$0]!.cls) }) }
        let roles = conditioningRoles(nodes, samplers: samplers)
        var positive: [JSON] = [], others: [JSON] = []
        func add(_ key: String, _ field: String, _ value: Any?) {
            guard let text = literal(value), let node = nodes[key] else { return }
            var labels = roles[key] ?? []
            if labels.isEmpty || !(["text", "prompt"] + labels).contains(field) { labels.append(field) }
            var isPositive = (roles[key] ?? []).contains("positive") && field != "negative" && field != "negative_prompt"
            if samplers.contains(key) && (field == "positive" || field == "positive_prompt") { isPositive = true }
            if isPositive {
                let polarity = (["Positive"] + labels.filter { $0 != "positive" }).joined(separator: " / ")
                positive.append(["label": "\(polarity) · \(node.title) (#\(key))", "text": text])
            } else {
                others.append(["label": "\(labels.joined(separator: " / ")) · \(node.title) (#\(key))", "text": text])
            }
        }
        let order = nodes.keys.sorted { (Int($0) ?? .max, $0) < (Int($1) ?? .max, $1) }
        for key in order {
            let node = nodes[key]!
            if slots[node.cls] != nil || primitives.contains(node.cls) { continue }
            let fields = encoders[node.cls] != nil || node.cls.lowercased().contains("textencode") ? textFields + promptFields : promptFields
            for f in fields where node.inputs[f] != nil { add(key, f, node.inputs[f]) }
        }
        for key in order where slots[nodes[key]!.cls] != nil { add(key, "selected slot", selectedSlot(nodes[key]!, nodes)) }
        return (positive, others)
    }

    static func ranked(_ lists: [[JSON]]) -> [JSON] {
        var seen = Set<String>(), out: [JSON] = []
        for c in lists.joined() { if let t = c["text"] as? String, seen.insert(t).inserted { out.append(["label": c["label"] ?? "", "text": t]) } }
        return out
    }

    /// metadata text chunks of the image ("prompt", "workflow", "sdmlx_positive_prompt")
    static func prompts(chunks: [String: String], imagePath: String?) -> [JSON] {
        var embedded: [JSON] = []
        if let s = chunks["sdmlx_positive_prompt"], let t = try? JSONSerialization.jsonObject(with: Data(s.utf8), options: .fragmentsAllowed) as? String {
            embedded.append(["label": "Positive · Embedded in PNG", "text": t])
        }
        for key in ["prompt", "workflow"] {
            guard let s = chunks[key], let g = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any] else { continue }
            let (pos, others) = choices(key == "prompt" ? apiGraph(g) : workflowGraph(g), imagePath: imagePath)
            if !pos.isEmpty || !others.isEmpty { return ranked([embedded, pos, others]) }
        }
        return ranked([embedded])
    }
}
