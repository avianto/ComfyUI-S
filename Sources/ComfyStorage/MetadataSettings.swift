import Foundation

/// Only the app can opt in. A client or workflow can further restrict an export.
public struct MetadataSettings {
    public static let pngKey = "embedPNGMetadata"
    public static let mp4Key = "embedMP4Metadata"
    public static let domainEnvironmentKey = "COMFYSWIFT_PREFERENCES_DOMAIN"
    public static let defaultValue = true
    public let png: Bool
    public let mp4: Bool

    /// Respect an existing PNG opt-out on upgrade, then keep the two choices independent.
    public static func initializeVideoPreference(_ defaults: UserDefaults = .standard) {
        guard defaults.object(forKey: mp4Key) == nil else { return }
        defaults.set(defaults.object(forKey: pngKey) as? Bool ?? defaultValue, forKey: mp4Key)
        defaults.synchronize()
    }

    public static func forNextJob() -> Self {
        guard let domain = ProcessInfo.processInfo.environment[domainEnvironmentKey] else {
            return Self(png: defaultValue, mp4: defaultValue)  // standalone server
        }
        let app = domain as CFString
        guard CFPreferencesAppSynchronize(app) else { return Self(png: false, mp4: false) }
        let png = CFPreferencesCopyAppValue(pngKey as CFString, app) as? Bool ?? defaultValue
        return Self(png: png, mp4: CFPreferencesCopyAppValue(mp4Key as CFString, app) as? Bool ?? png)
    }
}
