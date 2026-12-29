// Keeps web pages in the user's browser away from the local server.
//
// The server has no login: whoever can send it a request can start jobs, read the image folders or move files to the Trash.
// A page on any website could do that from the browser of the same Mac. Like ComfyUI, requests from other sites are refused:
// - Sec-Fetch-Site "cross-site"/"same-site" (set by the browser, a page cannot change it), except for opening the editor itself
// - an Origin that is not this server (also covers the WebSocket, which browsers allow across sites)
// - while the server only listens on this Mac: a Host other than 127.0.0.1/localhost (DNS rebinding)
// Programs such as curl or scripts send none of these headers and keep working.

import Foundation
import HTTPTypes
import Hummingbird

struct LocalOnlyMiddleware<Context: RequestContext>: RouterMiddleware {
    let listensOnLoopback: Bool

    /// "127.0.0.1:8199", "[::1]:8199", "localhost" -> host without port
    static func hostName(_ authority: String) -> String {
        let a = authority.lowercased()
        if a.hasPrefix("[") { return String(a.dropFirst().prefix { $0 != "]" }) }
        return a.filter { $0 == ":" }.count > 1 ? a : String(a.prefix { $0 != ":" })
    }
    static func isLoopback(_ name: String) -> Bool {
        let n = hostName(name)
        return n == "localhost" || n == "::1" || (n.hasPrefix("127.") && n.split(separator: ".").count == 4 && n.allSatisfy { $0.isNumber || $0 == "." })
    }

    static func allowed(path: String, method: HTTPRequest.Method, authority: String?, origin: String?, fetchSite: String?, loopbackOnly: Bool) -> Bool {
        if loopbackOnly, let authority, !isLoopback(authority) { return false }
        if let s = fetchSite?.lowercased(), s == "cross-site" || s == "same-site", !(method == .get && path == "/") { return false }
        if let origin {
            // "null" (sandboxed frames, files) and anything that is not http(s)://<this server> is foreign
            guard let o = URLComponents(string: origin), let h = o.host, let authority else { return false }
            let own = h.contains(":") && !h.hasPrefix("[") ? "[\(h)]" : h
            guard (own + (o.port.map { ":\($0)" } ?? "")).lowercased() == authority.lowercased() else { return false }
        }
        return true
    }

    func handle(_ request: Request, context: Context, next: (Request, Context) async throws -> Response) async throws -> Response {
        let ok = Self.allowed(path: request.uri.path, method: request.method, authority: request.head.authority,
                              origin: request.headers[.origin], fetchSite: request.headers[HTTPField.Name("Sec-Fetch-Site")!], loopbackOnly: listensOnLoopback)
        guard ok else {
            log("Rejected cross-origin request: \(request.method.rawValue) \(request.uri.path)")
            return textResponse("Forbidden: request from another site", status: .forbidden)
        }
        return try await next(request, context)
    }
}
