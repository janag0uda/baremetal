import AppKit
import Combine
import Darwin
import Foundation
import SwiftUI

// MARK: - Data Models

struct HealthMetrics: Codable, Equatable {
    var prefill_tok_s: Double?
    var decode_tok_s: Double?
    var avg_tok_round: Double?
}

struct HealthResponse: Codable, Equatable {
    var status: String
    var stage: String?
    var busy: Bool?
    var engine: String?
    var arch: String?
    var arch_label: String?
    var spec_mode: String?
    var supports_vision: Bool?
    var model: String?
    var model_path: String?
    var core_gb: Double?
    var max_ctx: Int?
    var port: Int?
    var ple_ram: Bool?
    var kv_int8: Bool?
    var mtp_k: Int?
    var residency_active: Bool?
    var residency_gb: Double?
    var prefill_bound_ms: Int?
    var load_ms: Double?
    var warm_ms: Double?
    var aux_hits: UInt64?
    var aux_misses: UInt64?
    // Back-compat with standalone qwen4flash /health
    var ple_hits: UInt64?
    var ple_misses: UInt64?
    var last_metrics: HealthMetrics?
}

struct DiscoveredModel: Identifiable, Hashable {
    let id: String // full path
    let name: String
    let arch: String // "qwen4_moe", "qwen4_exp", or "nemochonk"
    let archLabel: String
    let sizeGB: Double
}

struct MemoryStats: Equatable {
    var totalGB: Double = 0
    var activeGB: Double = 0
    var wiredGB: Double = 0
    var compressedGB: Double = 0
    var usedGB: Double { activeGB + wiredGB + compressedGB }
    var usedFraction: Double { totalGB > 0 ? min(1.0, usedGB / totalGB) : 0 }
}

// MARK: - System Memory Helper

func readUnifiedMemory() -> MemoryStats {
    var stats = MemoryStats()
    stats.totalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    var vmStat = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
    let hostPort = mach_host_self()
    let kr = withUnsafeMutablePointer(to: &vmStat) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            host_statistics64(hostPort, HOST_VM_INFO64, $0, &count)
        }
    }
    if kr == KERN_SUCCESS {
        let pageSize = Double(vm_kernel_page_size)
        let toGB = pageSize / 1_073_741_824.0
        stats.activeGB = Double(vmStat.active_count) * toGB
        stats.wiredGB = Double(vmStat.wire_count) * toGB
        stats.compressedGB = Double(vmStat.compressor_page_count) * toGB
    }
    return stats
}

// MARK: - ViewModel

@MainActor
final class BaremetalViewModel: ObservableObject {
    @Published var health: HealthResponse? = nil
    @Published var isOnline: Bool = false
    @Published var isTransitioning: Bool = false
    @Published var transitionLabel: String = ""
    @Published var memory: MemoryStats = readUnifiedMemory()
    @Published var decodeHistory: [Double] = []
    @Published var models: [DiscoveredModel] = []
    @Published var selectedModelPath: String = ""

    // Server settings
    @Published var port: Int = 8081
    @Published var maxCtx: Int = 131072
    @Published var pleRam: Bool = true
    @Published var kvInt8: Bool = false
    @Published var mtpK: Int = 3
    @Published var dflashBlock: Int = 8
    @Published var autoRestart: Bool = true

    // Quick test prompt
    @Published var quickPrompt: String = ""
    @Published var quickReply: String = ""
    @Published var quickBusy: Bool = false
    @Published var copiedURL: Bool = false
    @Published var statusNote: String = ""

    var isReady: Bool { isOnline && health?.status == "ready" && !isTransitioning }

    private var pollTask: Task<Void, Never>?
    private var managedProcess: Process?
    private var lastRecordedDecode: Double = 0
    private var lastServerModelPath: String = ""
    private var lastSyncedServerKey: String = ""
    private var pollGeneration: UInt64 = 0
    private var consecutiveFailures: Int = 0
    private var offlineScanCounter: Int = 0
    private var isAutoAttachedPort: Bool = false
    private let httpSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        cfg.urlCache = nil
        cfg.timeoutIntervalForRequest = 2.5
        cfg.timeoutIntervalForResource = 3.0
        return URLSession(configuration: cfg)
    }()

    static func canonicalPath(_ path: String) -> String {
        let expanded = (path as NSString).expandingTildeInPath
        return URL(fileURLWithPath: expanded).standardizedFileURL.resolvingSymlinksInPath().path
    }

    static func parseMtpK(from specMode: String?) -> Int? {
        guard let sm = specMode?.lowercased() else { return nil }
        if sm == "none" || sm == "off" { return 0 }
        if let r = sm.range(of: "mtp-k") {
            let digits = sm[r.upperBound...].prefix(while: { $0.isNumber })
            return Int(digits)
        }
        return nil
    }

    static func parseDflashBlock(from specMode: String?) -> Int? {
        guard let sm = specMode?.lowercased() else { return nil }
        if sm == "none" || sm == "off" { return 0 }
        if let r = sm.range(of: "dflash2-b") {
            let digits = sm[r.upperBound...].prefix(while: { $0.isNumber })
            return Int(digits)
        }
        if sm.contains("b16") { return 16 }
        if sm.contains("b8") { return 8 }
        return nil
    }

    var hasPendingChanges: Bool {
        guard isOnline, let h = health, let liveMP = h.model_path, !liveMP.isEmpty else { return false }
        let sel = Self.canonicalPath(selectedModelPath)
        let live = Self.canonicalPath(liveMP)
        if sel != live { return true }
        if let hc = h.max_ctx, hc > 0, maxCtx != hc { return true }
        let arch = h.arch ?? models.first(where: { $0.id == sel })?.arch ?? ""
        if arch == "qwen4_moe" {
            if let hp = h.ple_ram, pleRam != hp { return true }
            if let hk = h.kv_int8, kvInt8 != hk { return true }
        } else if arch == "muse_glimmer" {
            if let liveBlock = Self.parseDflashBlock(from: h.spec_mode), dflashBlock != liveBlock {
                return true
            }
        } else if arch == "qwen4_exp" || arch == "nemochonk" {
            if let liveMtp = Self.parseMtpK(from: h.spec_mode) ?? h.mtp_k, mtpK != liveMtp {
                return true
            }
        }
        return false
    }

    func applyArchDefaultsIfSwitched(to path: String) {
        let canon = Self.canonicalPath(path)
        if !lastServerModelPath.isEmpty && canon == lastServerModelPath { return }
        guard let model = models.first(where: { $0.id == canon }) else { return }
        let prevArch = health?.arch ?? ""
        if model.arch != prevArch {
            switch model.arch {
            case "nemochonk": mtpK = 2
            case "qwen4_exp": mtpK = 3
            case "muse_glimmer": dflashBlock = 8
            default: break
            }
        }
    }

    static var projectRoot: String {
        if let env = ProcessInfo.processInfo.environment["BAREMETAL_ROOT"], !env.isEmpty {
            return env
        }
        let bundleDir = Bundle.main.bundleURL.deletingLastPathComponent().path
        if FileManager.default.fileExists(atPath: "\(bundleDir)/baremetal") {
            return bundleDir
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/projects/baremetal"
    }

    var binaryPath: String { "\(Self.projectRoot)/baremetal" }
    var showcasePath: String { "\(Self.projectRoot)/showcase.html" }
    var launchAgentLabel: String { "com.local.qwen4flash-server" }
    var launchAgentPlistPath: String {
        "\(FileManager.default.homeDirectoryForCurrentUser.path)/Library/LaunchAgents/\(launchAgentLabel).plist"
    }
    var launchAgentErrLogPath: String {
        "\(FileManager.default.homeDirectoryForCurrentUser.path)/Library/Logs/qwen4flash-server.err.log"
    }
    var noAutoRestartFlagPath: String {
        "\(FileManager.default.homeDirectoryForCurrentUser.path)/.baremetal-no-autorestart"
    }
    var logPath: String { "/tmp/baremetal-menu-server.log" }
    var baseURL: String { "http://127.0.0.1:\(port)" }

    init() {
        autoRestart = !FileManager.default.fileExists(atPath: noAutoRestartFlagPath)
        scanModels()
        startPolling()
    }

    func setAutoRestart(_ enabled: Bool) {
        autoRestart = enabled
        let flagPath = noAutoRestartFlagPath
        let plistPath = launchAgentPlistPath
        if enabled {
            try? FileManager.default.removeItem(atPath: flagPath)
            Self.setLaunchAgentKeepAlive(plistPath: plistPath, keepAlive: true)
            if !isOnline {
                statusNote = "Auto-Restart ON — starting baremetal..."
                startOrSwitchServer()
            } else {
                statusNote = "Auto-Restart ON (60s watchdog active)"
            }
        } else {
            FileManager.default.createFile(atPath: flagPath, contents: Data("paused\n".utf8))
            Self.setLaunchAgentKeepAlive(plistPath: plistPath, keepAlive: false)
            statusNote = isOnline
                ? "Auto-Restart OFF — click Stop to free GPU/RAM"
                : "Auto-Restart OFF (GPU/RAM free)"
        }
    }

    func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.pollOnce()
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    func refreshNow() async {
        await pollOnce()
    }

    nonisolated static func isConnectionRefused(_ error: Error) -> Bool {
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain && ns.code == URLError.cannotConnectToHost.rawValue {
            return true
        }
        if ns.domain == NSPOSIXErrorDomain && ns.code == Int(POSIXErrorCode.ECONNREFUSED.rawValue) {
            return true
        }
        return false
    }

    nonisolated static func discoverListeningBaremetalPorts() -> [Int] {
        let (_, out) = runShell("lsof -nP -a -c baremetal -iTCP -sTCP:LISTEN -Fn 2>/dev/null || true")
        var ports: [Int] = []
        for line in out.split(whereSeparator: \.isNewline) {
            guard line.hasPrefix("n"), let colon = line.lastIndex(of: ":") else { continue }
            let portStr = line[line.index(after: colon)...]
            if let p = Int(portStr), p > 0, p < 65536, !ports.contains(p) {
                ports.append(p)
            }
        }
        return ports
    }

    private func probeHealth(port p: Int, timeout: TimeInterval = 2.5) async -> (HealthResponse?, Error?) {
        guard let url = URL(string: "http://127.0.0.1:\(p)/health") else { return (nil, nil) }
        var req = URLRequest(url: url)
        req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        req.timeoutInterval = timeout
        do {
            let (data, resp) = try await httpSession.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                return (nil, nil)
            }
            let decoded = try JSONDecoder().decode(HealthResponse.self, from: data)
            if decoded.engine == "baremetal" && decoded.arch != "acemusic" {
                return (decoded, nil)
            }
            return (nil, nil)
        } catch {
            return (nil, error)
        }
    }

    private func applyOnlineHealth(_ decoded: HealthResponse, onPort activePort: Int) {
        consecutiveFailures = 0
        offlineScanCounter = 0
        if port != activePort {
            port = activePort
            isAutoAttachedPort = (activePort != 8081)
        }
        if health != decoded { health = decoded }
        if !isOnline { isOnline = true }

        if let mp = decoded.model_path, !mp.isEmpty {
            let canon = Self.canonicalPath(mp)
            let serverKey = "\(canon)|\(activePort)|\(decoded.max_ctx ?? 0)|\(decoded.spec_mode ?? "")|\(decoded.ple_ram ?? false)|\(decoded.kv_int8 ?? false)|\(decoded.mtp_k ?? -1)"
            if serverKey != lastSyncedServerKey {
                if !lastServerModelPath.isEmpty && canon != lastServerModelPath {
                    decodeHistory.removeAll()
                    lastRecordedDecode = 0
                }
                if !models.contains(where: { $0.id == canon }) {
                    scanModels()
                }
                if !models.contains(where: { $0.id == canon }) {
                    let fallbackName = decoded.model ?? URL(fileURLWithPath: canon).lastPathComponent
                    models.append(DiscoveredModel(
                        id: canon,
                        name: fallbackName,
                        arch: decoded.arch ?? "unknown",
                        archLabel: decoded.arch_label ?? decoded.arch ?? "Unknown",
                        sizeGB: decoded.core_gb ?? 0
                    ))
                }
                if selectedModelPath != canon { selectedModelPath = canon }
                if let hc = decoded.max_ctx, [16384, 32768, 65536, 131072].contains(hc), maxCtx != hc {
                    maxCtx = hc
                }
                if let hp = decoded.ple_ram, pleRam != hp { pleRam = hp }
                if let hk = decoded.kv_int8, kvInt8 != hk { kvInt8 = hk }
                let arch = decoded.arch ?? ""
                if arch == "muse_glimmer" {
                    if let b = Self.parseDflashBlock(from: decoded.spec_mode), dflashBlock != b {
                        dflashBlock = b
                    }
                } else if arch == "qwen4_exp" || arch == "nemochonk" {
                    if let k = Self.parseMtpK(from: decoded.spec_mode) ?? decoded.mtp_k, mtpK != k {
                        mtpK = k
                    }
                }
                lastSyncedServerKey = serverKey
                lastServerModelPath = canon
            } else if selectedModelPath.isEmpty {
                selectedModelPath = canon
            }
        }

        if decoded.status == "ready" && !isTransitioning {
            if statusNote.hasPrefix("Switching") || statusNote.hasPrefix("Launching") ||
               statusNote.hasPrefix("Stopped") || statusNote.hasPrefix("Failed") ||
               statusNote.hasPrefix("Auto-Restart") || statusNote.hasPrefix("Model unloaded") ||
               statusNote.hasPrefix("Unloading") {
                statusNote = ""
            }
        }

        if let tps = decoded.last_metrics?.decode_tok_s, tps > 0.1 {
            if abs(tps - lastRecordedDecode) > 0.05 || decodeHistory.isEmpty {
                lastRecordedDecode = tps
                decodeHistory.append(tps)
                if decodeHistory.count > 16 { decodeHistory.removeFirst() }
            }
        }
    }

    private func markOffline() {
        if isOnline { isOnline = false }
        if health != nil { health = nil }
        lastServerModelPath = ""
        lastSyncedServerKey = ""
    }

    func pollOnce() async {
        // Never mutate @Published state while a macOS menu/Picker dropdown is tracking!
        if RunLoop.main.currentMode == .eventTracking { return }

        let mem = readUnifiedMemory()
        if abs(mem.usedGB - memory.usedGB) >= 0.1 || abs(mem.wiredGB - memory.wiredGB) >= 0.1 || abs(mem.totalGB - memory.totalGB) >= 0.1 {
            memory = mem
        }

        let arNow = !FileManager.default.fileExists(atPath: noAutoRestartFlagPath)
        if arNow != autoRestart { autoRestart = arNow }

        if isTransitioning { return }
        let gen = pollGeneration
        let curPort = port

        let (decoded, err) = await probeHealth(port: curPort, timeout: 2.5)
        guard gen == pollGeneration, !isTransitioning else { return }

        if let d = decoded {
            applyOnlineHealth(d, onPort: curPort)
            return
        }

        // Handle failure: immediate offline on connection refused, 2-strike debounce on timeout
        if let e = err, !Self.isConnectionRefused(e) {
            consecutiveFailures += 1
            if consecutiveFailures < 2 && isOnline {
                return
            }
        } else {
            consecutiveFailures = 2
        }

        markOffline()

        // Auto-discover a live baremetal LLM server on another port
        offlineScanCounter += 1
        var candidates = [8081, 8083, 8080, 8084].filter { $0 != curPort }
        if offlineScanCounter % 4 == 1 {
            let discovered = await Task.detached(priority: .utility) {
                Self.discoverListeningBaremetalPorts()
            }.value
            guard gen == pollGeneration, !isTransitioning else { return }
            for dp in discovered where dp != curPort && !candidates.contains(dp) {
                candidates.append(dp)
            }
        }
        for cp in candidates {
            let (found, _) = await probeHealth(port: cp, timeout: 0.45)
            guard gen == pollGeneration, !isTransitioning else { return }
            if let fd = found {
                applyOnlineHealth(fd, onPort: cp)
                return
            }
        }
        if isAutoAttachedPort {
            port = 8081
            isAutoAttachedPort = false
        }
    }

    func scanModels() {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let root = "\(home)/.mlx-serve/models"
        let fm = FileManager.default
        var found: [DiscoveredModel] = []

        if let orgs = try? fm.contentsOfDirectory(atPath: root) {
            for org in orgs.sorted() {
                let orgDir = "\(root)/\(org)"
                guard let repos = try? fm.contentsOfDirectory(atPath: orgDir) else { continue }
                for repo in repos.sorted() {
                    let modelDir = "\(orgDir)/\(repo)"
                    let cfgPath = "\(modelDir)/config.json"
                    guard let data = try? Data(contentsOf: URL(fileURLWithPath: cfgPath)),
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
                    let mt = obj["model_type"] as? String ?? ""
                    let tmt = (obj["text_config"] as? [String: Any])?["model_type"] as? String ?? ""
                    let arch: String
                    let label: String
                    if mt == "qwen4_moe" || tmt == "qwen4_moe_text" {
                        arch = "qwen4_moe"
                        label = "Qwen4-35B-A3B"
                    } else if mt == "qwen4_exp" || tmt == "qwen4_exp_text" {
                        arch = "qwen4_exp"
                        label = "Qwen3.8-Flash-Next"
                    } else if mt == "nemochonk" || mt == "mistral_large5" || tmt == "nemochonk" {
                        arch = "nemochonk"
                        label = "NemoChonk-Nano-95B-A7B"
                    } else if mt == "muse_glimmer" || tmt == "muse_glimmer_text" {
                        arch = "muse_glimmer"
                        label = "Muse-Glimmer-1.5-30B"
                    } else if mt == "minicpmo" || mt == "minicpmo5_5" || tmt == "qwen3_5_moe_text" {
                        arch = "minicpmo"
                        label = "MiniCPM-o-5.5"
                    } else {
                        continue
                    }
                    // Quick size estimate of safetensors in directory
                    var totalBytes: Int64 = 0
                    if let files = try? fm.contentsOfDirectory(atPath: modelDir) {
                        for f in files where f.hasSuffix(".safetensors") || f.hasSuffix(".bin") {
                            if let attrs = try? fm.attributesOfItem(atPath: "\(modelDir)/\(f)"),
                               let sz = attrs[.size] as? NSNumber {
                                totalBytes += sz.int64Value
                            }
                        }
                    }
                    found.append(DiscoveredModel(
                        id: Self.canonicalPath(modelDir),
                        name: repo,
                        arch: arch,
                        archLabel: label,
                        sizeGB: Double(totalBytes) / 1e9
                    ))
                }
            }
        }
        // Keep active server model selectable even if outside ~/.mlx-serve/models
        if let liveMP = health?.model_path, !liveMP.isEmpty {
            let canon = Self.canonicalPath(liveMP)
            if !found.contains(where: { $0.id == canon }) {
                found.append(DiscoveredModel(
                    id: canon,
                    name: health?.model ?? URL(fileURLWithPath: canon).lastPathComponent,
                    arch: health?.arch ?? "unknown",
                    archLabel: health?.arch_label ?? health?.arch ?? "Unknown",
                    sizeGB: health?.core_gb ?? 0
                ))
            }
        }
        self.models = found
        if selectedModelPath.isEmpty, let first = found.first {
            selectedModelPath = first.id
        } else if !selectedModelPath.isEmpty {
            let canonSel = Self.canonicalPath(selectedModelPath)
            if selectedModelPath != canonSel && found.contains(where: { $0.id == canonSel }) {
                selectedModelPath = canonSel
            }
        }
    }

    var menuBarLabel: String {
        if isTransitioning { return "BM ↻" }
        guard isOnline, let h = health else { return "BM" }
        if h.busy == true { return "BM ···" }
        if h.status == "loading" || h.status == "warming" { return "BM ↻" }
        if let tps = h.last_metrics?.decode_tok_s, tps > 0.5 {
            return String(format: "%.0f t/s", tps)
        }
        return "BM"
    }

    var statusColor: Color {
        if isTransitioning { return Color(red: 1.0, green: 0.68, blue: 0.20) }
        guard isOnline, let h = health else { return .gray }
        if h.busy == true { return Color(red: 0.25, green: 0.85, blue: 1.0) }
        switch h.status {
        case "ready": return Color(red: 0.35, green: 0.92, blue: 0.55)
        case "loading", "warming": return Color(red: 1.0, green: 0.68, blue: 0.20)
        default: return Color(red: 1.0, green: 0.35, blue: 0.35)
        }
    }

    var auxHits: UInt64 { health?.aux_hits ?? health?.ple_hits ?? 0 }
    var auxMisses: UInt64 { health?.aux_misses ?? health?.ple_misses ?? 0 }
    var auxHitPct: Double {
        let tot = auxHits + auxMisses
        return tot > 0 ? (100.0 * Double(auxHits) / Double(tot)) : 0.0
    }

    func startOrSwitchServer() {
        guard !isTransitioning else { return }
        guard !selectedModelPath.isEmpty else {
            statusNote = "Select a model first"
            return
        }
        guard FileManager.default.isExecutableFile(atPath: binaryPath) else {
            statusNote = "Binary not found at \(binaryPath)"
            return
        }

        let targetPath = Self.canonicalPath(selectedModelPath)
        let targetName = URL(fileURLWithPath: targetPath).lastPathComponent
        let selectedArch = models.first(where: { $0.id == targetPath })?.arch ?? "qwen4_moe"
        var args = [
            "--serve",
            "--host", "127.0.0.1",
            "--port", "\(port)",
            "--ctx", "\(maxCtx)",
            "--no-lock",
            "--keep-alive", "120",
            "--prefill-bound-ms", "2000",
            "--model", targetPath
        ]
        if selectedArch == "qwen4_moe" {
            args += ["--ple-io", pleRam ? "ram" : "mmap"]
            if kvInt8 { args += ["--kv", "int8"] }
        } else if selectedArch == "muse_glimmer" {
            if dflashBlock == 0 {
                args += ["--no-dflash"]
            } else {
                args += ["--mtp", "\(dflashBlock)"]
            }
        } else if selectedArch == "minicpmo" {
            // Omni 35B-A3B MoE (Text + Vision + Audio + TTS + CausalHiFT)
        } else {
            args += ["--mtp", "\(mtpK)"]
        }

        let wasOnline = isOnline
        pollGeneration &+= 1
        isTransitioning = true
        transitionLabel = wasOnline ? "Switching to \(targetName)..." : "Starting \(targetName)..."
        statusNote = transitionLabel
        isOnline = false
        health = nil
        lastServerModelPath = ""
        lastSyncedServerKey = ""
        decodeHistory.removeAll()
        lastRecordedDecode = 0

        let useLaunchAgent = (port == 8081 && FileManager.default.fileExists(atPath: launchAgentPlistPath))
        let bin = binaryPath
        let root = Self.projectRoot
        let plistPath = launchAgentPlistPath
        let label = launchAgentLabel
        let errLog = launchAgentErrLogPath
        let directLog = logPath
        let pPort = port

        Task.detached(priority: .userInitiated) { [weak self] in
            let lockPath = "/tmp/baremetal-switching.lock"
            FileManager.default.createFile(atPath: lockPath, contents: Data())
            defer { try? FileManager.default.removeItem(atPath: lockPath) }

            Self.stopServerBlocking(port: pPort, label: label)

            if useLaunchAgent {
                let errMsg = Self.updateAndBootstrapLaunchAgent(
                    plistPath: plistPath,
                    label: label,
                    binaryPath: bin,
                    args: args,
                    workingDir: root,
                    errLogPath: errLog,
                    keepAlive: !FileManager.default.fileExists(atPath: "\(FileManager.default.homeDirectoryForCurrentUser.path)/.baremetal-no-autorestart")
                )
                await MainActor.run {
                    if let err = errMsg {
                        self?.statusNote = "Switch failed: \(err)"
                    } else {
                        self?.statusNote = "Launching \(targetName) on :\(pPort)..."
                    }
                }
            } else {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: bin)
                proc.arguments = args
                proc.currentDirectoryURL = URL(fileURLWithPath: root)

                FileManager.default.createFile(atPath: directLog, contents: nil)
                if let fh = FileHandle(forWritingAtPath: directLog) {
                    fh.truncateFile(atOffset: 0)
                    proc.standardOutput = fh
                    proc.standardError = fh
                }
                do {
                    try proc.run()
                    await MainActor.run {
                        self?.managedProcess = proc
                        self?.statusNote = "Launching \(targetName) on :\(pPort)..."
                    }
                    try? await Task.sleep(nanoseconds: 1_200_000_000)
                    if !proc.isRunning {
                        let tail = Self.readLastNonEmptyLine(path: directLog) ?? "exit code \(proc.terminationStatus)"
                        await MainActor.run {
                            self?.statusNote = "Failed: \(tail)"
                        }
                    }
                } catch {
                    await MainActor.run {
                        self?.statusNote = "Launch failed: \(error.localizedDescription)"
                    }
                }
            }

            try? await Task.sleep(nanoseconds: 800_000_000)
            await MainActor.run {
                self?.isTransitioning = false
                self?.transitionLabel = ""
                self?.pollGeneration &+= 1
            }
            await self?.pollOnce()
        }
    }

    func unloadModel() {
        if autoRestart { setAutoRestart(false) }
        stopServer()
    }

    func stopServer() {
        guard !isTransitioning else { return }
        let pPort = port
        let label = launchAgentLabel
        if let p = managedProcess, p.isRunning {
            p.terminate()
            managedProcess = nil
        }
        pollGeneration &+= 1
        isTransitioning = true
        transitionLabel = "Unloading model..."
        statusNote = "Unloading model on :\(pPort)..."
        lastServerModelPath = ""
        lastSyncedServerKey = ""
        isOnline = false
        health = nil

        Task.detached(priority: .userInitiated) { [weak self] in
            let lockPath = "/tmp/baremetal-switching.lock"
            FileManager.default.createFile(atPath: lockPath, contents: Data())
            defer { try? FileManager.default.removeItem(atPath: lockPath) }

            Self.stopServerBlocking(port: pPort, label: label)
            await MainActor.run {
                self?.isOnline = false
                self?.health = nil
                self?.isTransitioning = false
                self?.transitionLabel = ""
                self?.pollGeneration &+= 1
                let paused = (self?.autoRestart == false)
                self?.statusNote = paused
                    ? "Model unloaded — GPU/RAM freed (app still running)"
                    : "Model unloaded — Auto-Restart ON (reloads within 60s)"
            }
            try? await Task.sleep(nanoseconds: 250_000_000)
            await self?.pollOnce()
        }
    }

    nonisolated private static func runShell(_ cmd: String) -> (Int32, String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = ["-c", cmd]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do {
            try p.run()
            p.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            let out = String(data: data, encoding: .utf8) ?? ""
            return (p.terminationStatus, out.trimmingCharacters(in: .whitespacesAndNewlines))
        } catch {
            return (-1, error.localizedDescription)
        }
    }

    nonisolated private static func stopServerBlocking(port: Int, label: String) {
        let script = """
        UID_NUM=$(id -u)
        launchctl bootout "gui/$UID_NUM/\(label)" 2>/dev/null || true
        launchctl bootout "gui/$UID_NUM/com.local.baremetal-server" 2>/dev/null || true
        PIDS=$(lsof -ti tcp:\(port) -sTCP:LISTEN 2>/dev/null || true)
        if [ -n "$PIDS" ]; then
            echo "$PIDS" | xargs kill 2>/dev/null || true
            for i in $(seq 1 25); do
                sleep 0.1
                [ -z "$(lsof -ti tcp:\(port) -sTCP:LISTEN 2>/dev/null)" ] && break
            done
            PIDS=$(lsof -ti tcp:\(port) -sTCP:LISTEN 2>/dev/null || true)
            if [ -n "$PIDS" ]; then
                echo "$PIDS" | xargs kill -9 2>/dev/null || true
                sleep 0.3
            fi
        fi
        """
        _ = runShell(script)
    }

    nonisolated private static func setLaunchAgentKeepAlive(plistPath: String, keepAlive: Bool) {
        let url = URL(fileURLWithPath: plistPath)
        guard let data = try? Data(contentsOf: url),
              var dict = try? PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any] else {
            return
        }
        dict["KeepAlive"] = keepAlive
        if let outData = try? PropertyListSerialization.data(fromPropertyList: dict, format: .xml, options: 0) {
            try? outData.write(to: url, options: .atomic)
        }
    }

    nonisolated private static func updateAndBootstrapLaunchAgent(
        plistPath: String,
        label: String,
        binaryPath: String,
        args: [String],
        workingDir: String,
        errLogPath: String,
        keepAlive: Bool
    ) -> String? {
        let url = URL(fileURLWithPath: plistPath)
        var dict: [String: Any] = [:]
        if let data = try? Data(contentsOf: url),
           let loaded = try? PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any] {
            dict = loaded
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        dict["Label"] = label
        dict["ProcessType"] = "Interactive"
        dict["ProgramArguments"] = [binaryPath] + args
        dict["WorkingDirectory"] = workingDir
        dict["EnvironmentVariables"] = ["HOME": home]
        dict["RunAtLoad"] = true
        dict["KeepAlive"] = keepAlive
        dict["ThrottleInterval"] = 5
        dict["StandardOutPath"] = "\(home)/Library/Logs/qwen4flash-server.log"
        dict["StandardErrorPath"] = errLogPath

        do {
            let outData = try PropertyListSerialization.data(fromPropertyList: dict, format: .xml, options: 0)
            try outData.write(to: url, options: .atomic)
        } catch {
            return "plist write: \(error.localizedDescription)"
        }

        let (rc, out) = runShell("UID_NUM=$(id -u); launchctl enable \"gui/$UID_NUM/\(label)\" 2>/dev/null || true; launchctl bootstrap \"gui/$UID_NUM\" \"\(plistPath)\"")
        if rc != 0 {
            return out.isEmpty ? "launchctl exit \(rc)" : out
        }
        return nil
    }

    nonisolated private static func readLastNonEmptyLine(path: String) -> String? {
        guard let txt = try? String(contentsOfFile: path, encoding: .utf8) else { return nil }
        return txt.split(whereSeparator: \.isNewline).map(String.init).last(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
    }

    func sendQuickPrompt() {
        let prompt = quickPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !quickBusy else { return }
        quickBusy = true
        quickReply = "Generating..."

        Task {
            defer { Task { @MainActor in self.quickBusy = false } }
            guard let url = URL(string: "\(baseURL)/v1/chat/completions") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 120
            let payload: [String: Any] = [
                "messages": [["role": "user", "content": prompt]],
                "max_tokens": 128,
                "enable_thinking": false,
                "stream": false
            ]
            req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
            do {
                let (data, _) = try await URLSession.shared.data(for: req)
                if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let choices = json["choices"] as? [[String: Any]],
                   let msg = choices.first?["message"] as? [String: Any],
                   let content = msg["content"] as? String {
                    self.quickReply = content.trimmingCharacters(in: .whitespacesAndNewlines)
                } else {
                    self.quickReply = String(data: data, encoding: .utf8) ?? "Empty response"
                }
                await pollOnce()
            } catch {
                self.quickReply = "Error: \(error.localizedDescription)"
            }
        }
    }

    func copyEndpoint() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString("\(baseURL)/v1", forType: .string)
        copiedURL = true
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            self.copiedURL = false
        }
    }

    func openShowcase() {
        if FileManager.default.fileExists(atPath: showcasePath) {
            NSWorkspace.shared.open(URL(fileURLWithPath: showcasePath))
        } else if let url = URL(string: "\(baseURL)/health") {
            NSWorkspace.shared.open(url)
        }
    }

    func openLogs() {
        let p = FileManager.default.fileExists(atPath: launchAgentErrLogPath)
            ? launchAgentErrLogPath
            : (FileManager.default.fileExists(atPath: logPath) ? logPath : "/tmp/qwen4flash-server.log")
        NSWorkspace.shared.open(URL(fileURLWithPath: p))
    }
}

// MARK: - Theme Palette (Obsidian & Molten Copper)

enum BMTheme {
    static let bg = Color(red: 0.055, green: 0.060, blue: 0.072)
    static let card = Color(red: 0.095, green: 0.102, blue: 0.120)
    static let border = Color.white.opacity(0.08)
    static let accent = Color(red: 0.96, green: 0.56, blue: 0.22)     // Molten Copper
    static let cyan = Color(red: 0.24, green: 0.84, blue: 0.92)       // Electric Cyan
    static let green = Color(red: 0.32, green: 0.90, blue: 0.54)
    static let amber = Color(red: 0.98, green: 0.76, blue: 0.24)
    static let purple = Color(red: 0.68, green: 0.48, blue: 1.00)
    static let red = Color(red: 0.95, green: 0.32, blue: 0.36)
    static let textPrimary = Color(red: 0.95, green: 0.96, blue: 0.98)
    static let textMuted = Color(red: 0.58, green: 0.62, blue: 0.70)
}

// MARK: - Popover UI

// MARK: - Full-Cell Interactive ButtonStyle + Pure SwiftUI Dropdown & Segmented Controls

struct BMInteractiveButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        BMInteractiveButtonBody(configuration: configuration)
    }
}

private struct BMInteractiveButtonBody: View {
    let configuration: ButtonStyle.Configuration
    @State private var hovering = false

    var body: some View {
        configuration.label
            .contentShape(Rectangle())
            .brightness(hovering && !configuration.isPressed ? 0.05 : 0)
            .opacity(configuration.isPressed ? 0.82 : 1.0)
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
            .animation(.easeOut(duration: 0.10), value: configuration.isPressed)
            .animation(.easeOut(duration: 0.12), value: hovering)
            .onHover { isOver in
                hovering = isOver
                if isOver { NSCursor.pointingHand.push() } else { NSCursor.pop() }
            }
    }
}

struct BMSelectOption<T: Hashable>: Identifiable {
    let value: T
    let label: String
    var id: T { value }
}

struct BMSelectDropdown<T: Hashable>: View {
    @Binding var selection: T
    let options: [BMSelectOption<T>]
    var compact: Bool = false
    var onSelect: ((T) -> Void)? = nil
    @State private var isExpanded: Bool = false

    private var currentLabel: String {
        options.first(where: { $0.value == selection })?.label ?? "Select"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Button(action: {
                withAnimation(.easeInOut(duration: 0.13)) { isExpanded.toggle() }
            }) {
                HStack(spacing: 5) {
                    Text(currentLabel)
                        .font(.system(size: compact ? 10.5 : 11, weight: .medium))
                        .foregroundColor(BMTheme.textPrimary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer(minLength: 4)
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 8.5, weight: .bold))
                        .foregroundColor(BMTheme.accent)
                }
                .padding(.horizontal, compact ? 7 : 9)
                .padding(.vertical, compact ? 4.5 : 6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.white.opacity(0.07))
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .stroke(isExpanded ? BMTheme.accent.opacity(0.75) : BMTheme.border, lineWidth: 1)
                )
                .cornerRadius(6)
            }
            .buttonStyle(BMInteractiveButtonStyle())

            if isExpanded {
                let list = VStack(alignment: .leading, spacing: 1) {
                    ForEach(options) { opt in
                        let sel = (opt.value == selection)
                        Button(action: {
                            selection = opt.value
                            onSelect?(opt.value)
                            withAnimation(.easeInOut(duration: 0.11)) { isExpanded = false }
                        }) {
                            HStack(spacing: 5) {
                                Image(systemName: sel ? "checkmark" : "")
                                    .font(.system(size: 8.5, weight: .bold))
                                    .foregroundColor(BMTheme.accent)
                                    .frame(width: 10)
                                Text(opt.label)
                                    .font(.system(size: compact ? 10 : 11, weight: sel ? .semibold : .regular))
                                    .foregroundColor(BMTheme.textPrimary)
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 4.5)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(sel ? BMTheme.accent.opacity(0.20) : Color.clear)
                            .cornerRadius(4)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                    }
                }
                Group {
                    if options.count > 7 {
                        ScrollView { list }.frame(maxHeight: 170)
                    } else {
                        list
                    }
                }
                .padding(4)
                .background(Color(red: 0.08, green: 0.085, blue: 0.105))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(BMTheme.accent.opacity(0.45), lineWidth: 1))
                .cornerRadius(7)
            }
        }
    }
}

struct BMSegmentedControl<T: Hashable>: View {
    @Binding var selection: T
    let options: [BMSelectOption<T>]
    var onSelect: ((T) -> Void)? = nil

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options) { opt in
                let active = (opt.value == selection)
                Button(action: {
                    selection = opt.value
                    onSelect?(opt.value)
                }) {
                    Text(opt.label)
                        .font(.system(size: 10.5, weight: active ? .bold : .medium, design: .monospaced))
                        .foregroundColor(active ? .black : BMTheme.textPrimary.opacity(0.85))
                        .frame(maxWidth: .infinity)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 5)
                        .background(active ? BMTheme.accent : Color.clear)
                        .cornerRadius(5)
                }
                .buttonStyle(BMInteractiveButtonStyle())
            }
        }
        .padding(2)
        .background(Color.white.opacity(0.06))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(7)
    }
}

// MARK: - Pure SwiftUI Model Dropdown (immune to macOS NSPopUpButton / NSMenu tracking bugs)

struct ModelDropdownSelector: View {
    @ObservedObject var vm: BaremetalViewModel
    var compact: Bool = false
    @State private var isExpanded: Bool = false

    private var selectedModel: DiscoveredModel? {
        vm.models.first(where: { $0.id == vm.selectedModelPath }) ?? vm.models.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button(action: {
                withAnimation(.easeInOut(duration: 0.14)) {
                    isExpanded.toggle()
                }
            }) {
                HStack(spacing: 6) {
                    if let m = selectedModel {
                        let isLive = (vm.health?.model_path.map(BaremetalViewModel.canonicalPath) == m.id)
                        if isLive {
                            Circle().fill(BMTheme.green).frame(width: 6, height: 6)
                        }
                        Text(m.name)
                            .font(.system(size: compact ? 11 : 12, weight: .medium))
                            .foregroundColor(BMTheme.textPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer(minLength: 4)
                        Text(compact
                             ? "\(String(format: "%.0fG", m.sizeGB))"
                             : "\(m.archLabel) · \(String(format: "%.0f", m.sizeGB)) GB")
                            .font(.system(size: compact ? 9.5 : 10, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                            .lineLimit(1)
                    } else {
                        Text("No models found")
                            .font(.system(size: compact ? 11 : 12))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                    }
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(BMTheme.accent)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, compact ? 6 : 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.white.opacity(0.07))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(isExpanded ? BMTheme.accent.opacity(0.75) : BMTheme.border, lineWidth: 1)
                )
                .cornerRadius(7)
                .contentShape(Rectangle())
            }
            .buttonStyle(BMInteractiveButtonStyle())

            if isExpanded {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(vm.models) { m in
                        let isSelected = (vm.selectedModelPath == m.id)
                        let isLive = (vm.health?.model_path.map(BaremetalViewModel.canonicalPath) == m.id)
                        Button(action: {
                            vm.selectedModelPath = m.id
                            vm.applyArchDefaultsIfSwitched(to: m.id)
                            withAnimation(.easeInOut(duration: 0.12)) {
                                isExpanded = false
                            }
                        }) {
                            HStack(spacing: 6) {
                                Image(systemName: isSelected ? "checkmark" : (isLive ? "circle.fill" : ""))
                                    .font(.system(size: isSelected ? 9.5 : 6, weight: .bold))
                                    .foregroundColor(isSelected ? BMTheme.accent : BMTheme.green)
                                    .frame(width: 12)
                                Text(m.name)
                                    .font(.system(size: compact ? 10.5 : 11.5, weight: isSelected ? .semibold : .regular))
                                    .foregroundColor(isSelected ? BMTheme.textPrimary : BMTheme.textPrimary.opacity(0.88))
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Spacer(minLength: 6)
                                Text(compact
                                     ? "\(String(format: "%.0fG", m.sizeGB))"
                                     : "\(m.archLabel) · \(String(format: "%.0f", m.sizeGB)) GB")
                                    .font(.system(size: compact ? 9 : 9.5, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, compact ? 5 : 6)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(isSelected ? BMTheme.accent.opacity(0.18) : Color.clear)
                            .cornerRadius(5)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                    }
                }
                .padding(5)
                .background(Color(red: 0.08, green: 0.085, blue: 0.105))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(BMTheme.accent.opacity(0.45), lineWidth: 1))
                .cornerRadius(8)
            }
        }
    }
}

struct BaremetalPopoverView: View {
    @ObservedObject var vm: BaremetalViewModel
    @ObservedObject var musicVM: MusicStudioViewModel
    @State private var showControls = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(BMTheme.accent.opacity(0.16))
                        .frame(width: 30, height: 30)
                    Image(systemName: "cpu.fill")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundColor(BMTheme.accent)
                }
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text("baremetal")
                            .font(.system(size: 14, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textPrimary)
                        Text("M1 ULTRA")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(BMTheme.accent.opacity(0.18))
                            .foregroundColor(BMTheme.accent)
                            .cornerRadius(4)
                    }
                    Text("Apple Metal 3.0 · 127.0.0.1:\(String(vm.port))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                }
                Spacer()
                HStack(spacing: 5) {
                    Circle()
                        .fill(vm.statusColor)
                        .frame(width: 7, height: 7)
                    Text(statusBadgeText)
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(vm.statusColor)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(vm.statusColor.opacity(0.12))
                .cornerRadius(99)
            }

            // Active Model Summary Card
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(vm.health?.model ?? "No Active Server")
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    if let arch = vm.health?.arch_label ?? vm.health?.engine {
                        Text(arch)
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(BMTheme.cyan)
                    }
                }

                if let h = vm.health {
                    HStack(spacing: 6) {
                        pill("CORE \(String(format: "%.1f GB", h.core_gb ?? 0))", color: BMTheme.textMuted)
                        pill("CTX \((h.max_ctx ?? 0) / 1024)K", color: BMTheme.textMuted)
                        if let spec = h.spec_mode {
                            pill("SPEC \(spec.uppercased())", color: BMTheme.accent)
                        }
                        if h.residency_active == true {
                            pill("RESIDENT \(String(format: "%.1fG", h.residency_gb ?? h.core_gb ?? 0))", color: BMTheme.green)
                        } else if h.status == "ready" {
                            pill("IDLE · RAM FREE", color: BMTheme.textMuted)
                        }
                    }
                    if h.status == "loading" || h.status == "warming" || h.status == "error",
                       let st = h.stage, !st.isEmpty {
                        Text(st)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(h.status == "error" ? BMTheme.red : BMTheme.amber)
                            .lineLimit(2)
                    }
                } else if vm.isTransitioning {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.mini)
                        Text(vm.transitionLabel)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(BMTheme.amber)
                    }
                } else {
                    Text(vm.statusNote.isEmpty ? "Click Start below to boot baremetal on :\(vm.port)" : vm.statusNote)
                        .font(.system(size: 10.5))
                        .foregroundColor(BMTheme.textMuted)
                }
            }
            .padding(10)
            .background(BMTheme.card)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
            .cornerRadius(10)

            // 4-Tile Live Telemetry Grid
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                metricTile(
                    title: "DECODE",
                    value: formatRate(vm.health?.last_metrics?.decode_tok_s),
                    unit: "tok/s",
                    accent: BMTheme.accent
                )
                metricTile(
                    title: "PREFILL",
                    value: formatRate(vm.health?.last_metrics?.prefill_tok_s),
                    unit: "tok/s",
                    accent: BMTheme.cyan
                )
                metricTile(
                    title: "SPEC AL",
                    value: String(format: "%.2fx", vm.health?.last_metrics?.avg_tok_round ?? 1.0),
                    unit: "tok/round",
                    accent: BMTheme.green
                )
                metricTile(
                    title: "AUX CACHE",
                    value: String(format: "%.0f%%", vm.auxHitPct),
                    unit: "\(vm.auxHits) hits",
                    accent: BMTheme.textPrimary
                )
            }

            // Sparkline Throughput Strip
            if !vm.decodeHistory.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("RECENT DECODE THROUGHPUT")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                        Text(String(format: "peak %.1f tok/s", vm.decodeHistory.max() ?? 0))
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundColor(BMTheme.accent)
                    }
                    HStack(alignment: .bottom, spacing: 3) {
                        let mx = max(vm.decodeHistory.max() ?? 1.0, 1.0)
                        ForEach(Array(vm.decodeHistory.enumerated()), id: \.offset) { _, val in
                            RoundedRectangle(cornerRadius: 2)
                                .fill(BMTheme.accent.opacity(0.85))
                                .frame(height: max(4, CGFloat(val / mx) * 24))
                        }
                    }
                    .frame(height: 26, alignment: .bottom)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(BMTheme.card)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(BMTheme.border, lineWidth: 1))
                .cornerRadius(8)
            }

            // Unified Memory Gauge
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("UNIFIED MEMORY")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                    Spacer()
                    Text(String(format: "%.1f / %.0f GB  (wired %.1f GB)",
                                vm.memory.usedGB, vm.memory.totalGB, vm.memory.wiredGB))
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary)
                }
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 4).fill(Color.white.opacity(0.08))
                        RoundedRectangle(cornerRadius: 4)
                            .fill(LinearGradient(colors: [BMTheme.cyan, BMTheme.accent], startPoint: .leading, endPoint: .trailing))
                            .frame(width: geo.size.width * CGFloat(vm.memory.usedFraction))
                    }
                }
                .frame(height: 6)
            }
            .padding(10)
            .background(BMTheme.card)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
            .cornerRadius(10)

            // Instant Ping / Quick Prompt
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    TextField("Quick ping prompt...", text: $vm.quickPrompt)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11.5))
                        .foregroundColor(BMTheme.textPrimary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 6)
                        .background(Color.white.opacity(0.06))
                        .cornerRadius(6)
                        .onSubmit { vm.sendQuickPrompt() }
                    Button(action: { vm.sendQuickPrompt() }) {
                        Image(systemName: vm.quickBusy ? "hourglass" : "paperplane.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.black)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(BMTheme.accent)
                            .cornerRadius(6)
                    }
                    .buttonStyle(BMInteractiveButtonStyle())
                    .disabled(!vm.isReady || vm.quickBusy)
                }
                if !vm.quickReply.isEmpty {
                    Text(vm.quickReply)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary.opacity(0.9))
                        .lineLimit(4)
                        .padding(7)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.black.opacity(0.35))
                        .cornerRadius(6)
                }
            }

            // Quick Auto-Restart & Power Strip (one-click pause for Blender / GPU work)
            HStack(spacing: 8) {
                Image(systemName: vm.autoRestart ? "arrow.triangle.2.circlepath" : "pause.circle.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(vm.autoRestart ? BMTheme.green : BMTheme.accent)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Auto-Restart Watchdog")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundColor(BMTheme.textPrimary)
                    Text(vm.autoRestart ? "Keeps engine alive every 60s" : "Paused — stays off when stopped")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                }
                Spacer()
                Toggle("", isOn: Binding(
                    get: { vm.autoRestart },
                    set: { vm.setAutoRestart($0) }
                ))
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.mini)
                .tint(BMTheme.green)

                Button(action: {
                    if vm.isOnline {
                        vm.unloadModel()
                    } else {
                        vm.startOrSwitchServer()
                    }
                }) {
                    HStack(spacing: 4) {
                        Image(systemName: vm.isOnline ? "eject.fill" : "play.fill")
                            .font(.system(size: 8.5, weight: .bold))
                        Text(vm.isOnline ? "Unload Model" : "Load")
                    }
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(vm.isOnline ? Color.red.opacity(0.22) : BMTheme.accent)
                    .foregroundColor(vm.isOnline ? Color(red: 1.0, green: 0.48, blue: 0.48) : .black)
                    .cornerRadius(6)
                }
                .buttonStyle(BMInteractiveButtonStyle())
                .disabled(vm.isTransitioning)
                .help(vm.isOnline ? "Unload loaded model & pause Auto-Restart to free GPU/RAM (keeps app running)" : "Load selected model on baremetal")
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(BMTheme.card)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
            .cornerRadius(10)

            // Collapsible Model Switcher & Server Controls
            DisclosureGroup(isExpanded: $showControls) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(alignment: .top, spacing: 6) {
                        ModelDropdownSelector(vm: vm, compact: true)
                        Button(action: { vm.scanModels() }) {
                            Image(systemName: "arrow.clockwise")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundColor(BMTheme.textMuted)
                                .padding(5)
                                .background(Color.white.opacity(0.06))
                                .cornerRadius(5)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                        .help("Rescan ~/.mlx-serve/models")
                    }

                    let selectedArch = vm.models.first(where: { $0.id == vm.selectedModelPath })?.arch ?? "qwen4_moe"
                    HStack(alignment: .top, spacing: 8) {
                        if selectedArch == "qwen4_moe" {
                            Toggle("PLE RAM", isOn: $vm.pleRam)
                                .toggleStyle(.checkbox)
                                .font(.system(size: 10.5))
                            Toggle("INT8 KV", isOn: $vm.kvInt8)
                                .toggleStyle(.checkbox)
                                .font(.system(size: 10.5))
                        } else if selectedArch == "muse_glimmer" {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("DFlash2")
                                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSelectDropdown(selection: $vm.dflashBlock, options: [
                                    BMSelectOption(value: 0, label: "Off"),
                                    BMSelectOption(value: 8, label: "B=8"),
                                    BMSelectOption(value: 16, label: "B=16"),
                                ], compact: true)
                                .frame(width: 82)
                            }
                        } else if selectedArch == "minicpmo" {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Omni")
                                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                Text("Vis · Aud · TTS")
                                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                    .foregroundColor(BMTheme.accent)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 3)
                                    .background(BMTheme.accent.opacity(0.14))
                                    .cornerRadius(4)
                            }
                        } else if selectedArch == "nemochonk" {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("MTP")
                                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSelectDropdown(selection: $vm.mtpK, options: [
                                    BMSelectOption(value: 0, label: "Off"),
                                    BMSelectOption(value: 1, label: "K=1"),
                                    BMSelectOption(value: 2, label: "K=2"),
                                    BMSelectOption(value: 3, label: "K=3"),
                                ], compact: true)
                                .frame(width: 78)
                            }
                        } else {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("MTP")
                                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSelectDropdown(selection: $vm.mtpK, options: [
                                    BMSelectOption(value: 0, label: "Off"),
                                    BMSelectOption(value: 1, label: "K=1"),
                                    BMSelectOption(value: 2, label: "K=2"),
                                    BMSelectOption(value: 3, label: "K=3"),
                                    BMSelectOption(value: 4, label: "K=4"),
                                ], compact: true)
                                .frame(width: 78)
                            }
                        }
                        Spacer()
                        VStack(alignment: .leading, spacing: 3) {
                            Text("CTX")
                                .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                .foregroundColor(BMTheme.textMuted)
                            BMSelectDropdown(selection: $vm.maxCtx, options: [
                                BMSelectOption(value: 16384, label: "16K"),
                                BMSelectOption(value: 32768, label: "32K"),
                                BMSelectOption(value: 65536, label: "64K"),
                                BMSelectOption(value: 131072, label: "128K"),
                            ], compact: true)
                            .frame(width: 82)
                        }
                    }
                    .foregroundColor(BMTheme.textPrimary)

                    HStack(spacing: 8) {
                        Button(action: { vm.startOrSwitchServer() }) {
                            Label(vm.isOnline ? "Switch / Restart" : "Start Server", systemImage: "bolt.fill")
                                .font(.system(size: 11, weight: .semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 6)
                                .background(BMTheme.accent)
                                .foregroundColor(.black)
                                .cornerRadius(7)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                        .disabled(vm.isTransitioning)

                        Button(action: { vm.unloadModel() }) {
                            Label("Unload", systemImage: "eject.fill")
                                .font(.system(size: 11, weight: .semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(Color.red.opacity(0.22))
                                .foregroundColor(Color(red: 1.0, green: 0.48, blue: 0.48))
                                .cornerRadius(7)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                        .disabled(!vm.isOnline || vm.isTransitioning)
                        .help("Unload loaded model & free GPU/RAM (keeps app running)")
                    }

                    if !vm.statusNote.isEmpty {
                        Text(vm.statusNote)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                    }
                }
                .padding(.top, 6)
            } label: {
                HStack {
                    Image(systemName: "slider.horizontal.3")
                        .foregroundColor(BMTheme.accent)
                    Text("Model Switcher & Server Controls")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(BMTheme.textPrimary)
                }
            }
            .padding(10)
            .background(BMTheme.card)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
            .cornerRadius(10)
            .onChange(of: showControls) { _, expanded in
                if expanded { vm.scanModels() }
            }

            // Action Footer
            HStack(spacing: 8) {
                Button(action: { StudioWindowManager.shared.open(llmVM: vm, musicVM: musicVM, initialTab: .music) }) {
                    HStack(spacing: 5) {
                        Image(systemName: "waveform.circle.fill")
                            .font(.system(size: 11.5, weight: .bold))
                        Text("Music Studio")
                            .font(.system(size: 10.5, weight: .bold))
                    }
                    .foregroundColor(.black)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5.5)
                    .background(LinearGradient(colors: [BMTheme.accent, Color(red: 1.0, green: 0.38, blue: 0.42)],
                                               startPoint: .leading, endPoint: .trailing))
                    .cornerRadius(6)
                }
                .buttonStyle(BMInteractiveButtonStyle())

                footerBtn("Studio", icon: "macwindow") {
                    StudioWindowManager.shared.open(llmVM: vm, musicVM: musicVM, initialTab: .llm)
                }
                footerBtn(vm.copiedURL ? "Copied" : "/v1",
                          icon: vm.copiedURL ? "checkmark" : "doc.on.doc") { vm.copyEndpoint() }
                footerBtn("Logs", icon: "doc.text") { vm.openLogs() }
                Spacer()
                Button(action: { NSApp.terminate(nil) }) {
                    Image(systemName: "power")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(BMTheme.textMuted)
                        .padding(6)
                        .background(Color.white.opacity(0.06))
                        .cornerRadius(6)
                }
                .buttonStyle(BMInteractiveButtonStyle())
                .help("Quit BaremetalMenu App (leaves running models loaded)")
            }
        }
        .padding(14)
        .frame(width: 380)
        .background(BMTheme.bg)
        .preferredColorScheme(.dark)
        .onAppear {
            Task {
                await vm.refreshNow()
                await musicVM.refreshNow()
            }
        }
    }

    private var statusBadgeText: String {
        if vm.isTransitioning { return "WAIT" }
        guard vm.isOnline, let h = vm.health else { return "OFFLINE" }
        if h.busy == true { return "GEN" }
        return h.status.uppercased()
    }

    private func formatRate(_ v: Double?) -> String {
        guard let x = v, x > 0.05 else { return "—" }
        return x >= 100 ? String(format: "%.0f", x) : String(format: "%.1f", x)
    }

    private func pill(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
            .foregroundColor(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 2.5)
            .background(color.opacity(0.14))
            .cornerRadius(4)
    }

    private func metricTile(title: String, value: String, unit: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundColor(BMTheme.textMuted)
            HStack(alignment: .lastTextBaseline, spacing: 4) {
                Text(value)
                    .font(.system(size: 18, weight: .bold, design: .monospaced))
                    .foregroundColor(accent)
                Text(unit)
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(BMTheme.textMuted)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(9)
    }

    private func footerBtn(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundColor(BMTheme.textPrimary)
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.07))
                .cornerRadius(6)
        }
        .buttonStyle(BMInteractiveButtonStyle())
    }
}

// MARK: - App Entrypoint

@MainActor
final class BaremetalAppState {
    static let shared = BaremetalAppState()
    static let appIcon: NSImage? = {
        if let url = Bundle.main.url(forResource: "AppIcon", withExtension: "icns"),
           let img = NSImage(contentsOf: url) {
            return img
        }
        return NSImage(named: "AppIcon")
    }()
    private let activityToken: NSObjectProtocol
    let llmVM = BaremetalViewModel()
    let musicVM = MusicStudioViewModel()

    private init() {
        activityToken = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiatedAllowingIdleSystemSleep],
            reason: "Live baremetal server monitoring"
        )
    }
}

final class BaremetalAppDelegate: NSObject, NSApplicationDelegate {
    private var observers: [NSObjectProtocol] = []
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    private var cancellables: Set<AnyCancellable> = []
    private var lastStatusTitle: String = ""
    private var lastStatusOnline: Bool? = nil

    @MainActor
    func openStudio(_ tab: StudioTab = .music) {
        popover?.performClose(nil)
        let s = BaremetalAppState.shared
        StudioWindowManager.shared.open(llmVM: s.llmVM, musicVM: s.musicVM, initialTab: tab)
    }

    @MainActor
    private func setupStatusItem() {
        let s = BaremetalAppState.shared
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = item.button {
            btn.target = self
            btn.action = #selector(togglePopover(_:))
            btn.sendAction(on: [.leftMouseUp, .rightMouseUp])
            btn.imagePosition = .imageLeading
            btn.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold)
        }
        statusItem = item

        let pop = NSPopover()
        pop.behavior = .transient
        pop.animates = true
        let hosting = NSHostingController(rootView: BaremetalPopoverView(vm: s.llmVM, musicVM: s.musicVM))
        pop.contentViewController = hosting
        popover = pop

        updateStatusButton()
        s.llmVM.objectWillChange
            .merge(with: s.musicVM.objectWillChange)
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in self?.updateStatusButton() }
            }
            .store(in: &cancellables)
    }

    @MainActor
    private func updateStatusButton() {
        guard let btn = statusItem?.button else { return }
        let s = BaremetalAppState.shared
        let online = s.llmVM.isOnline || s.musicVM.isOnline
        let label: String
        if s.musicVM.isGenerating {
            label = " ♪ \(s.musicVM.currentStage.uppercased())"
        } else if s.llmVM.isOnline {
            label = " \(s.llmVM.menuBarLabel)"
        } else if s.musicVM.isOnline {
            label = " ♪ ACE"
        } else {
            label = " \(s.llmVM.menuBarLabel)"
        }
        if label != lastStatusTitle {
            btn.title = label
            lastStatusTitle = label
        }
        if online != lastStatusOnline {
            let sym = online ? "bolt.fill" : "bolt.slash"
            let cfg = NSImage.SymbolConfiguration(pointSize: 11, weight: .semibold)
            btn.image = NSImage(systemSymbolName: sym, accessibilityDescription: "baremetal")?.withSymbolConfiguration(cfg)
            lastStatusOnline = online
        }
    }

    @MainActor
    @objc private func togglePopover(_ sender: Any?) {
        guard let pop = popover, let btn = statusItem?.button else { return }
        if pop.isShown {
            pop.performClose(sender)
        } else {
            NSApp.activate(ignoringOtherApps: true)
            pop.show(relativeTo: btn.bounds, of: btn, preferredEdge: .minY)
            pop.contentViewController?.view.window?.makeKey()
            triggerRefresh()
        }
    }

    private func triggerRefresh() {
        Task { @MainActor in
            let s = BaremetalAppState.shared
            await s.llmVM.refreshNow()
            await s.musicVM.refreshNow()
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { @MainActor in
            if let icon = BaremetalAppState.appIcon {
                NSApp.applicationIconImage = icon
            }
            self.setupStatusItem()
        }
        let nc = NotificationCenter.default
        observers.append(nc.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            self?.triggerRefresh()
        })
        observers.append(NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            self?.triggerRefresh()
        })
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            Task { @MainActor in self.openStudio(.music) }
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            Task { @MainActor in self.openStudio(.music) }
        }
        return true
    }
}

@main
struct BaremetalMenuApp: App {
    @NSApplicationDelegateAdaptor(BaremetalAppDelegate.self) var appDelegate

    var body: some Scene {
        Settings { EmptyView() }
    }
}
