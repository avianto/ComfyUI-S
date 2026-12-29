// Checks a submitted prompt before it is queued, with ComfyUI's error format.

import Foundation

struct PromptValidation {
    var outputs: [String] = []
    var error: JSON? = nil
    var nodeErrors: JSON = [:]
}

func validatePrompt(_ prompt: JSON, nodes: [String: NodeDef]) -> PromptValidation {
    var v = PromptValidation()

    func linkSource(_ value: Any) -> (String, Int)? {
        guard let a = value as? [Any], a.count == 2, let slot = asInt(a[1]) else { return nil }
        if let s = a[0] as? String { return (s, slot) }
        if let n = a[0] as? NSNumber { return (n.stringValue, slot) }
        return nil
    }

    // Unknown node types: fail like ComfyUI does for missing custom nodes.
    for (id, raw) in prompt {
        guard let node = raw as? JSON, let cls = node["class_type"] as? String else {
            v.error = ["type": "invalid_prompt", "message": "Cannot execute because a node is missing the class_type property.",
                       "details": "Node ID '#\(id)'", "extra_info": [:]]
            return v
        }
        if nodes[cls] == nil {
            v.error = ["type": "missing_node_type",
                       "message": "Node '\(cls)' is unavailable in the Swift version.",
                       "details": "Node ID '#\(id)'",
                       "extra_info": ["node_id": id, "class_type": cls, "node_title": cls]]
            return v
        }
    }

    for (id, raw) in prompt {
        let node = raw as! JSON
        let def = nodes[node["class_type"] as! String]!
        if def.outputNode { v.outputs.append(id) }
        let inputs = node["inputs"] as? JSON ?? [:]
        var errors: [JSON] = []
        for (name, spec) in def.required {
            guard let value = inputs[name] else {
                if def.defaultedInputs.contains(name) { continue }
                errors.append(["type": "required_input_missing", "message": "Required input is missing",
                               "details": name, "extra_info": ["input_name": name]])
                continue
            }
            if let (src, _) = linkSource(value) {
                if prompt[src] == nil {
                    errors.append(["type": "exception_during_inner_validation", "message": "Linked node \(src) missing",
                                   "details": name, "extra_info": ["input_name": name]])
                }
                continue
            }
            if !def.looseCombos.contains(name), let options = spec.first as? [String], let s = value as? String, !options.contains(s) {
                errors.append(["type": "value_not_in_list", "message": "Value not in list",
                               "details": "\(name): '\(s)' is outside \(options) (unsupported in Swift)",
                               "extra_info": ["input_name": name, "received_value": s]])
            }
        }
        if !errors.isEmpty {
            v.nodeErrors[id] = ["errors": errors, "dependent_outputs": [String](), "class_type": def.name]
        }
    }

    // Links that lead back to their own node: the executor would follow them forever (stack overflow)
    if let cycle = findCycle(prompt, from: v.outputs.sorted()) {
        let path = cycle.map { id in "\((prompt[id] as? JSON)?["class_type"] as? String ?? "?") (#\(id))" }.joined(separator: " → ")
        for id in Set(cycle) {
            let cls = (prompt[id] as? JSON)?["class_type"] as? String ?? ""
            var errors = (v.nodeErrors[id] as? JSON)?["errors"] as? [JSON] ?? []
            errors.append(["type": "dependency_cycle", "message": "Circular link: this node depends on itself through other nodes",
                           "details": path, "extra_info": ["cycle_nodes": cycle]])
            v.nodeErrors[id] = ["errors": errors, "dependent_outputs": [String](), "class_type": cls]
        }
    }

    if v.outputs.isEmpty {
        v.error = ["type": "prompt_no_outputs", "message": "Prompt has no outputs", "details": "", "extra_info": [:]]
    } else if !v.nodeErrors.isEmpty {
        v.error = ["type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation",
                   "details": "", "extra_info": [:]]
    }
    return v
}

/// The first closed loop of links upstream of `outputs`, as node ids with the first one repeated at the end; nil without one.
/// Iterative, so a long chain cannot exhaust the stack either.
func findCycle(_ prompt: JSON, from outputs: [String]) -> [String]? {
    func sources(_ id: String) -> [String] {
        let inputs = (prompt[id] as? JSON)?["inputs"] as? JSON ?? [:]
        return inputs.keys.sorted().compactMap { k in
            guard let a = inputs[k] as? [Any], a.count == 2, asInt(a[1]) != nil else { return nil }
            return a[0] as? String ?? (a[0] as? NSNumber)?.stringValue
        }
    }
    var done: Set<String> = [], onPath: Set<String> = []
    for start in outputs where !done.contains(start) {
        var path = [(id: start, next: 0, sources: sources(start))]
        onPath = [start]
        while let top = path.last {
            guard top.next < top.sources.count else {
                done.insert(top.id); onPath.remove(top.id); path.removeLast()
                continue
            }
            path[path.count - 1].next += 1
            let src = top.sources[top.next]
            if onPath.contains(src) {
                return path.map(\.id).drop { $0 != src } + [src]
            }
            if !done.contains(src), prompt[src] != nil {
                path.append((src, 0, sources(src)))
                onPath.insert(src)
            }
        }
    }
    return nil
}

/// Map legacy input names and combo labels before validating an API workflow.
func normalizeLegacyInputs(_ prompt: JSON, nodes: [String: NodeDef]) -> JSON {
    var out = prompt
    for (id, raw) in prompt {
        guard var node = raw as? JSON, let cls = node["class_type"] as? String, let def = nodes[cls],
              var inputs = node["inputs"] as? JSON else { continue }
        if cls == "SDMLX_HiresFix" {
            // Retired inputs must not override the chosen sampler or scheduler.
            inputs.removeValue(forKey: KreaTurboSteps.key)
            inputs.removeValue(forKey: "krea2_turbo_fixed_steps")
        }
        if def.required.contains(where: { $0.0 == "sdmlx_model" }), inputs["sdmlx_model"] == nil, let legacy = inputs["mlx_model"] {
            inputs["sdmlx_model"] = legacy
            inputs.removeValue(forKey: "mlx_model")
        }
        // Earlier versions stored the visible German combo labels in API prompts.
        if cls == "SDMLXLTX2Sampler", let value = inputs["precision"] as? String {
            if value == "genau" { inputs["precision"] = "precise" }
            if value == "schnell" { inputs["precision"] = "fast" }
        }
        if cls == "SDMLX_MaskCrop", inputs["mode"] as? String == "nur Maske" {
            inputs["mode"] = "mask only"
        }
        node["inputs"] = (try? def.resolveModels(inputs)) ?? inputs
        out[id] = node
    }
    return out
}
