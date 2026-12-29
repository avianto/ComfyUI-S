import AppKit
import WebKit
// run <js file> : runs it in the editor page and prints the result
let body = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let app = NSApplication.shared; app.setActivationPolicy(.accessory)
let cfg = WKWebViewConfiguration(); cfg.websiteDataStore = .nonPersistent()
cfg.userContentController.addUserScript(WKUserScript(source: """
(() => { const q=new Map(); let id=0, on=false; const c=new MessageChannel(); let last=0;
 const pump=()=>{ const n=performance.now(); if(n-last<4){ c.port2.postMessage(0); return; } last=n; on=false; const a=[...q]; q.clear(); window.__raf=(window.__raf||0)+1; for(const [,f] of a) try{f(n)}catch(e){console.error(e)} };
 c.port1.onmessage=pump;
 window.requestAnimationFrame=f=>{q.set(++id,f); if(!on){on=true;c.port2.postMessage(0);} return id;}; window.cancelAnimationFrame=i=>q.delete(i); })();
""", injectionTime: .atDocumentStart, forMainFrameOnly: true))
final class Mouse: NSObject, WKScriptMessageHandlerWithReply {
  weak var view: WKWebView?
  func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage, replyHandler: @escaping @MainActor (Any?, String?) -> Void) {
    let d = m.body as! [String: Any], t = d["t"] as! String, x = d["x"] as! Double, y = d["y"] as! Double
    let p = NSPoint(x: x, y: view!.bounds.height - y)
    let k: NSEvent.EventType = t == "down" ? .leftMouseDown : t == "up" ? .leftMouseUp : t == "drag" ? .leftMouseDragged : .mouseMoved
    let e = NSEvent.mouseEvent(with: k, location: p, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: view!.window!.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: t == "up" ? 0 : 1)!
    switch k { case .leftMouseDown: view!.mouseDown(with: e); case .leftMouseUp: view!.mouseUp(with: e); case .leftMouseDragged: view!.mouseDragged(with: e); default: view!.mouseMoved(with: e) }
    replyHandler(true, nil)
  }
}
let mouse = Mouse(); cfg.userContentController.addScriptMessageHandler(mouse, contentWorld: .page, name: "mouse")
let v = WKWebView(frame: NSRect(x: 0, y: 0, width: 1300, height: 900), configuration: cfg)
mouse.view = v
let w = NSWindow(contentRect: v.frame, styleMask: [.borderless], backing: .buffered, defer: false)
w.contentView = v; w.setFrameOrigin(NSPoint(x: -5000, y: -5000)); w.orderBack(nil)
v.load(URLRequest(url: URL(string: "http://127.0.0.1:\(ProcessInfo.processInfo.environment["PORT"] ?? "8197")/")!))
let pre = "const sl=ms=>new Promise(r=>setTimeout(r,ms)); for(let i=0;i<150&&!(window.comfyAPI?.app?.app?.graph);i++) await sl(200); await sl(4000); const app=window.comfyAPI.app.app;\n"
Task { @MainActor in
  try? await Task.sleep(for: .seconds(3))
  do { print(try await v.callAsyncJavaScript(pre + body, arguments: [:], in: nil, contentWorld: .page) ?? "nil") } catch { print("ERR", (error as NSError).userInfo) }
  exit(0)
}
app.run()
