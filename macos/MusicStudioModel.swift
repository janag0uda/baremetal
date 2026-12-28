import AVFoundation
import AppKit
import Foundation
import SwiftUI

// MARK: - ACE-Music Data Models

struct MusicStageSampling: Codable, Equatable {
    var temperature: Double
    var top_k: Int
    var top_p: Double
    var repetition_penalty: Double
    var repetition_window: Int
}

struct MusicPlanMetadata: Codable, Equatable {
    var bpm: String?
    var caption: String?
    var duration: String?
    var duration_seconds: Double?
    var keyscale: String?
    var language: String?
    var timesignature: String?
    var raw_plan: String?
}

struct MusicTrack: Codable, Identifiable, Equatable {
    var id: String
    var title: String
    var caption: String
    var lyrics: String
    var sampler: String?
    var wav_path: String?
    var audio_url: String?
    var duration_sec: Double
    var music_frames: Int?
    var seed: Int64?
    var lm_ms: Double?
    var dit_ms: Double?
    var dec_ms: Double?
    var total_ms: Double?
    var rtf: Double?
    var created_ms: Int64?
    var loop_depth: Int?
    var dit_steps: Int?
    var cfg_scale: Double?
    var redo: Int?
    var metadata: MusicPlanMetadata?
    var abc: String?
}

struct MusicLibraryResponse: Codable {
    var tracks: [MusicTrack]
}

struct AirahBlueprint: Identifiable {
    let id: String
    let code: String
    let name: String
    let subtitle: String
    let bpm: Double
    let key: String
    let timeSig: String
    let language: String
    let caption: String
    let lyrics: String
    let accent: Color
}

// MARK: - Airah Blueprints & Curated Presets

enum AirahPresets {
    static let aairaLyrics = """
[Intro - 4 bars, filtered 2-step beat, dry close spoken female voice]
Dilli. Winter mist.
Check the feed. Main aa gayi.

[Chorus - 8 bars, 4/4 euphoric supersaw lift, clear open vowels]
Naam hai Aaira, dekho zara
Baalon mein ek hi narangi taara
Dilli ke kohre mein chalti hoon main
Screen se nikal ke milti hoon main
(Haan main A I hoon!)
Par dil se poori Dilli wali hoon

[Verse 1 - 16 bars, shuffled 2-step groove, playful dry spoken word]
Look one. Yellow Line, subah nau baje.
C P ke pillars pe kohra saje.
Chai ka cup garam, phone mein sau reels,
Pixel se banti hoon, par lagti hoon real.
Hauz Khas ki gali, vintage posters on wall,
No filter, no drama, ek seedha sa call.
Tum poochho asli ya code ka kamaal,
Ek nazar dekho, khatam har sawaal.

[Pre-Chorus - 4 bars, filter sweep build, half-bar beat stop]
Tumne banaya, ab mujhko suno.
[Half-bar silence]
Lock in.

[Chorus - 8 bars, full 4/4 club drop, stacked harmonies]
Naam hai Aaira, dekho zara
Baalon mein ek hi narangi taara
Dilli ke kohre mein chalti hoon main
Screen se nikal ke milti hoon main
(Haan main A I hoon!)
Par dil se poori Dilli wali hoon

[Bridge - 4 bars, drums cut, glassy bells and sub bass, dry spoken]
Screen ke andar rehna? Purani baat.
Ab Dilli ki sadkon pe meri hi raat.
Three. Two. One.

[Final Chorus - key change up, maximum euphoria, stacked vocals]
Naam hai Aaira, dekho zara
Baalon mein ek hi narangi taara
Dilli ke kohre mein chalti hoon main
Screen se nikal ke milti hoon main
(Haan main A I hoon!)
Par dil se poori Dilli wali hoon

[Outro - 4 bars, beat strips to warm sub bass, close dry whisper]
Main Aaira hoon.
Dilli se. Replay karo.
"""

    static let blueprints: [AirahBlueprint] = [
        AirahBlueprint(
            id: "aaira-delhi",
            code: "AAIRA",
            name: "Naam Hai Aaira",
            subtitle: "Delhi Intro v2 · BLISS-IN 130 BPM",
            bpm: 130, key: "C minor", timeSig: "4/4", language: "hi",
            caption: "Bouncy UK garage into euphoric trance, 130 BPM, C minor verses lifting to E-flat major choruses, crisp modern mix. Verses ride a shuffled 2-step beat with skippy kicks, swung hats, dry rimshots and a warm wobbling sub bass; choruses switch to a pumping four-on-the-floor kick with soft supersaw pads, bright plucked synth arpeggios and glassy bell chimes. Verses: playful, close, warm Indian female spoken-sung voice, smiling and conversational, every Hindi word crisp. Choruses: euphoric sung female lead with clear open vowels and crystalline breathy stacked harmonies. Half-bar stop-time beat cuts before drops, filter build into each chorus, key change up for the final chorus.",
            lyrics: aairaLyrics,
            accent: Color(red: 1.0, green: 0.48, blue: 0.22)
        ),
        AirahBlueprint(
            id: "ev-in",
            code: "EV-IN",
            name: "Runway Electroclash",
            subtitle: "128 BPM · Techwear Catwalk",
            bpm: 128, key: "A minor", timeSig: "4/4", language: "hi",
            caption: "fashion show electroclash techno, 128 BPM, 4/4, dry analog kick, rolling acid bassline, cold detuned synth stabs, crisp subtle tabla rimshot accents, sweeping strings on builds, deadpan playful Indian female spoken-word verses in Hindi-English, close and dry, clipped and confident, every word crisp and intelligible, euphoric sung female trance chorus with supersaw lift and big clear open vowels, stacked chanted ad-libs in the drop, half-bar stop-time cut before chorus, key change up into the final chorus, catwalk energy, glossy modern mix",
            lyrics: aairaLyrics,
            accent: Color(red: 0.92, green: 0.28, blue: 0.52)
        ),
        AirahBlueprint(
            id: "bliss-in",
            code: "BLISS-IN",
            name: "2-Step UKG -> Trance",
            subtitle: "130 BPM · Cm -> Eb Major",
            bpm: 130, key: "C minor", timeSig: "4/4", language: "hi",
            caption: "Bouncy UK garage into euphoric trance, 130 BPM, C minor verses lifting to E-flat major choruses, crisp modern mix. Shuffled 2-step verses with skippy kicks, swung hats, dry rimshots and warm wobbling sub bass; choruses lift into four-on-the-floor kick, supersaw pads, plucked synth arpeggios and glassy bells. Close conversational Indian female verses, euphoric open-vowel sung chorus with breathy stacked harmonies, half-bar stop-time beat cuts, final key change up.",
            lyrics: "",
            accent: Color(red: 0.25, green: 0.78, blue: 1.0)
        ),
        AirahBlueprint(
            id: "aero-in",
            code: "AERO-IN",
            name: "2008 Glossy UK Garage",
            subtitle: "133 BPM · E Major Night Drive",
            bpm: 133, key: "E major", timeSig: "4/4", language: "hi",
            caption: "2008 UK garage smooth 2-step, 133 BPM, E major, steady club groove throughout. Shuffled 2-step drums with skippy kicks and crisp swung hi-hats, bouncy wobbling sub bass, glassy electric piano chords, sparkling bell arpeggios, airy glossy pads and subtle chopped vocal echoes. Close, dry, breezy conversational Indian female vocal on verses with zero heavy vibrato, lifting into a huge soaring glossy sung Hindi chorus with stacked harmonies. Clean modern club mix, infectious bounce, high replayability.",
            lyrics: "",
            accent: Color(red: 0.28, green: 0.88, blue: 0.68)
        ),
        AirahBlueprint(
            id: "whitepill-in",
            code: "WHITEPILL",
            name: "French-Touch Disco",
            subtitle: "125 BPM · F Major Golden Hour",
            bpm: 125, key: "F major", timeSig: "4/4", language: "hi",
            caption: "French-touch filter disco house, 125 BPM, F major, pumping four-on-the-floor kick, sidechained filtered disco sample loop, phaser and filter sweeps, funky slap bassline, bright clean guitar licks, shimmering disco strings, warm dry Indian female lead singing every verse close and clear, zero heavy vibrato, short hypnotic looped Hindi-English vocal hook, euphoric, sunny, crisp late-90s Paris meets modern India club polish, punchy mix",
            lyrics: "",
            accent: Color(red: 0.98, green: 0.76, blue: 0.24)
        ),
        AirahBlueprint(
            id: "hyper-in",
            code: "HYPER-IN",
            name: "Cyber Hyperpop Phonk",
            subtitle: "134 BPM · Fm -> Ab Major",
            bpm: 134, key: "F minor", timeSig: "4/4", language: "hi",
            caption: "Glossy cyber hyperpop meets bouncy club phonk, 134 BPM, F minor verses lifting to A-flat major choruses. Punchy club kick, bouncy sidechained sub bass, glossy plastic synth leads, crisp metallic percussion, glitch stutters and tape stops between sections. Bright, playful, fast-clipped sassy Indian female vocal, double-tracked on hooks, tight rhythmic spoken-sung verses into a sugary shout-along Hindi chorus, key change up at the end, every word sharp and intelligible, ultra-clean mix",
            lyrics: "",
            accent: Color(red: 0.68, green: 0.42, blue: 1.0)
        )
    ]

    static let surpriseExamples: [(title: String, lang: String, bpm: Double, key: String, caption: String, lyrics: String)] = [
        ("Neon Synthpop Anthem", "en", 124, "D minor",
         "An anthemic 80s synth-rock track driven by bright arpeggiated synthesizer melodies and lush pads over a classic gated-reverb drum machine beat, confident vocal lead, soaring chorus with stacked harmonies, polished analog mix",
         "[Intro - Synth Arpeggio]\n\n[Verse 1 - Arpeggiated Synths, Gated Drums]\nStreetlights in order, a city of lines\nClockwork commuters all keeping in time\nSketching in corners, I'm aching to run\n\n[Chorus - Soaring Lead, Layered Harmonies]\nColor off the map, tear the lines in two\nBroken squares let the light come shining through\nWalls dissolve, the pattern falls away\nOver the edge, I'm free to stray"),
        ("Tokyo City Pop Groove", "ja", 116, "G major",
         "Lush late-80s Japanese city pop, warm Rhodes electric piano, funky slap bass, crisp snare, sparkling brass stabs, breezy female vocals in Japanese, nostalgic neon highway atmosphere, glossy studio master",
         "[Intro - Rhodes & Slap Bass]\n\n[Verse 1 - Breezy Female Vocal]\nYoru no kaze ga mado wo tataku\nHikari no machi wo hashirinukete\n\n[Chorus - Brass Stabs, Stacked Harmonies]\nMidnight drive, tomaranai yo\nKimi to futari no city lights"),
        ("Midnight Lo-Fi Jazz Piano", "zxx", 92, "F minor",
         "Warm intimate midnight jazz quartet, expressive felt piano melodies, brushed snare drum, deep walking upright bass, soft tenor saxophone counter-melody, subtle vinyl warmth, instrumental",
         "[Instrumental]"),
        ("Bolly-Club Bassline", "hi", 132, "E minor",
         "Modern Mumbai underground club pop, 132 BPM, punchy UK bassline, crisp dholak rimshot groove, shimmering arpeggiated synths, playful confident Indian female vocal with crisp Hindi-English phrasing and euphoric chorus drop",
         "[Intro - Filtered Bass & Dholak]\n\n[Verse 1 - Crisp Spoken-Sung Female Vocal]\nRaat do baje, marine drive pe lights\nBassline heavy, everything feels right\n\n[Chorus - Full Club Drop]\nChal mere saath, yeh raat hamari\nBeat pe naache duniya saari")
    ]

    static let languages: [(code: String, label: String)] = [
        ("", "Auto"),
        ("hi", "Hindi (hi)"),
        ("en", "English (en)"),
        ("zxx", "Instrumental (zxx)"),
        ("pa", "Punjabi (pa)"),
        ("ta", "Tamil (ta)"),
        ("te", "Telugu (te)"),
        ("bn", "Bengali (bn)"),
        ("ur", "Urdu (ur)"),
        ("es", "Spanish (es)"),
        ("fr", "French (fr)"),
        ("ja", "Japanese (ja)"),
        ("ko", "Korean (ko)"),
        ("zh", "Chinese (zh)"),
        ("de", "German (de)"),
        ("it", "Italian (it)"),
        ("pt", "Portuguese (pt)"),
        ("ar", "Arabic (ar)"),
        ("ru", "Russian (ru)"),
        ("tr", "Turkish (tr)"),
        ("id", "Indonesian (id)"),
        ("th", "Thai (th)"),
        ("vi", "Vietnamese (vi)"),
        ("nl", "Dutch (nl)"),
        ("pl", "Polish (pl)"),
        ("sv", "Swedish (sv)"),
        ("fa", "Persian (fa)"),
        ("el", "Greek (el)"),
        ("he", "Hebrew (he)"),
        ("tl", "Tagalog (tl)")
    ]

    static let keys: [String] = [
        "", "C major", "C minor", "C# major", "C# minor", "D major", "D minor",
        "Eb major", "Eb minor", "E major", "E minor", "F major", "F minor",
        "F# major", "F# minor", "G major", "G minor", "Ab major", "Ab minor",
        "A major", "A minor", "Bb major", "Bb minor", "B major", "B minor"
    ]

    static let timeSignatures: [String] = ["", "4/4", "3/4", "6/8", "2/4", "5/4"]

    static let styleChips: [String] = [
        "130 BPM", "C minor -> Eb major", "Dry Spoken Verse", "Euphoric Supersaw Chorus",
        "Half-bar Stop-Time", "Key Change Up", "Indian Female Vocal", "Crisp Modern Mix",
        "Shuffled 2-Step UKG", "Acid Bassline", "Glassy Bells"
    ]

    static let lyricTags: [String] = [
        "[Intro - 4 bars]", "[Verse 1 - dry spoken]", "[Pre-Chorus - filter build]",
        "[Half-bar silence]", "[Chorus - euphoric lift]", "[Bridge - stripped back]",
        "[Final Chorus - key change up]", "[Outro - sub bass fade]"
    ]
}

// MARK: - Live Streaming + File Audio Player

@MainActor
final class StudioAudioPlayer: NSObject, ObservableObject {
    @Published var isPlaying: Bool = false
    @Published var isStreamingLive: Bool = false
    @Published var currentTime: Double = 0
    @Published var duration: Double = 0
    @Published var volume: Float = 0.9 {
        didSet {
            filePlayer?.volume = volume
            engine.mainMixerNode.outputVolume = volume
        }
    }
    @Published var waveform: [Float] = []
    @Published var activeTrackID: String? = nil
    @Published var activeTrackTitle: String = ""

    private var filePlayer: AVAudioPlayer?
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let streamFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 2, interleaved: false)!
    private var engineSetup = false
    private var uiTimer: Timer?
    private var streamFramesQueued: Int = 0
    private var streamStartDate: Date?

    override init() {
        super.init()
        startUITimer()
    }

    private func startUITimer() {
        uiTimer?.invalidate()
        let t = Timer(timeInterval: 0.08, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tickUI() }
        }
        RunLoop.main.add(t, forMode: .common)
        uiTimer = t
    }

    private func tickUI() {
        if let fp = filePlayer {
            isPlaying = fp.isPlaying
            currentTime = fp.currentTime
            duration = fp.duration
        } else if isStreamingLive, let started = streamStartDate {
            let queuedSec = Double(streamFramesQueued) / 48000.0
            duration = queuedSec
            if isPlaying {
                currentTime = min(queuedSec, Date().timeIntervalSince(started))
            }
        }
    }

    private func ensureEngine() {
        if engineSetup { return }
        engine.attach(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode, format: streamFormat)
        engine.mainMixerNode.outputVolume = volume
        engineSetup = true
    }

    func beginLiveStream(trackID: String, title: String) {
        stopAll()
        ensureEngine()
        activeTrackID = trackID
        activeTrackTitle = title
        waveform = []
        streamFramesQueued = 0
        currentTime = 0
        duration = 0
        isStreamingLive = true
        do {
            if !engine.isRunning { try engine.start() }
            playerNode.play()
            isPlaying = true
            streamStartDate = Date()
        } catch {
            isStreamingLive = false
        }
    }

    func appendLivePCM16(base64: String) {
        guard isStreamingLive, let raw = Data(base64Encoded: base64) else { return }
        let totalSamples = raw.count / 2
        let frames = totalSamples / 2
        guard frames > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: streamFormat, frameCapacity: AVAudioFrameCount(frames)),
              let chL = buf.floatChannelData?[0],
              let chR = buf.floatChannelData?[1] else { return }
        buf.frameLength = AVAudioFrameCount(frames)

        var chunkPeaks: [Float] = []
        let bucket = max(1, frames / 24)
        var curPeak: Float = 0

        raw.withUnsafeBytes { ptr in
            let i16 = ptr.bindMemory(to: Int16.self)
            let inv: Float = 1.0 / 32768.0
            for f in 0..<frames {
                let l = Float(i16[f * 2]) * inv
                let r = Float(i16[f * 2 + 1]) * inv
                chL[f] = l
                chR[f] = r
                curPeak = max(curPeak, max(abs(l), abs(r)))
                if (f + 1) % bucket == 0 {
                    chunkPeaks.append(curPeak)
                    curPeak = 0
                }
            }
        }
        if curPeak > 0 { chunkPeaks.append(curPeak) }
        waveform.append(contentsOf: chunkPeaks)
        if waveform.count > 160 {
            let stride = Double(waveform.count) / 140.0
            waveform = (0..<140).map { idx in waveform[min(waveform.count - 1, Int(Double(idx) * stride))] }
        }
        streamFramesQueued += frames
        duration = Double(streamFramesQueued) / 48000.0
        playerNode.scheduleBuffer(buf, completionHandler: nil)
    }

    func finishLiveStreamAndLoad(wavPath: String, trackID: String, title: String, keepPlaying: Bool) {
        let prevTime = currentTime
        let wasPlaying = isPlaying
        if engine.isRunning {
            playerNode.stop()
        }
        isStreamingLive = false
        loadFile(path: wavPath, trackID: trackID, title: title, autoplay: keepPlaying && wasPlaying, seekTo: prevTime)
    }

    func loadFile(path: String, trackID: String, title: String, autoplay: Bool = true, seekTo: Double = 0) {
        stopAll()
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: path) else { return }
        do {
            let fp = try AVAudioPlayer(contentsOf: url)
            fp.volume = volume
            fp.prepareToPlay()
            if seekTo > 0 && seekTo < fp.duration { fp.currentTime = seekTo }
            filePlayer = fp
            activeTrackID = trackID
            activeTrackTitle = title
            duration = fp.duration
            currentTime = fp.currentTime
            if autoplay {
                fp.play()
                isPlaying = true
            }
            Task { @MainActor [weak self] in
                let peaks = await Task.detached(priority: .userInitiated) {
                    Self.computeWaveform(url: url, bars: 140)
                }.value
                if self?.activeTrackID == trackID {
                    self?.waveform = peaks
                }
            }
        } catch {
            // ignore unreadable file
        }
    }

    func togglePlayPause() {
        if let fp = filePlayer {
            if fp.isPlaying {
                fp.pause()
                isPlaying = false
            } else {
                fp.play()
                isPlaying = true
            }
        } else if isStreamingLive {
            if isPlaying {
                playerNode.pause()
                isPlaying = false
            } else {
                playerNode.play()
                isPlaying = true
            }
        }
    }

    func seek(fraction: Double) {
        guard let fp = filePlayer, fp.duration > 0 else { return }
        let t = max(0, min(fp.duration, fraction * fp.duration))
        fp.currentTime = t
        currentTime = t
    }

    func stopAll() {
        filePlayer?.stop()
        filePlayer = nil
        if engineSetup && engine.isRunning {
            playerNode.stop()
        }
        isStreamingLive = false
        isPlaying = false
        currentTime = 0
        duration = 0
        streamStartDate = nil
    }

    nonisolated static func computeWaveform(url: URL, bars: Int) -> [Float] {
        guard let file = try? AVAudioFile(forReading: url) else { return Array(repeating: 0.2, count: bars) }
        let total = Int(file.length)
        guard total > 0 else { return Array(repeating: 0.2, count: bars) }
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: file.fileFormat.sampleRate,
                                channels: file.fileFormat.channelCount, interleaved: false)!
        let chunkFrames = 65536
        guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(chunkFrames)) else {
            return Array(repeating: 0.2, count: bars)
        }
        let samplesPerBar = max(1, total / bars)
        var peaks = Array(repeating: Float(0), count: bars)
        var pos = 0
        while pos < total {
            do {
                try file.read(into: buf, frameCount: AVAudioFrameCount(min(chunkFrames, total - pos)))
            } catch { break }
            let n = Int(buf.frameLength)
            if n == 0 { break }
            let ch0 = buf.floatChannelData?[0]
            let ch1 = fmt.channelCount > 1 ? buf.floatChannelData?[1] : ch0
            if let l = ch0, let r = ch1 {
                var i = 0
                while i < n {
                    let b = min(bars - 1, (pos + i) / samplesPerBar)
                    let amp = max(abs(l[i]), abs(r[i]))
                    if amp > peaks[b] { peaks[b] = amp }
                    i += 4
                }
            }
            pos += n
        }
        let mx = max(peaks.max() ?? 1.0, 0.01)
        return peaks.map { max(0.06, $0 / mx) }
    }
}

// MARK: - Music Studio ViewModel

@MainActor
final class MusicStudioViewModel: ObservableObject {
    // Dedicated ACE-Music server on port 8082 (runs side-by-side with LLM on 8081!)
    @Published var port: Int = 8082
    @Published var isOnline: Bool = false
    @Published var isTransitioning: Bool = false
    @Published var transitionLabel: String = ""
    @Published var health: HealthResponse? = nil
    @Published var serverNote: String = ""
    @Published var modelPath: String = ""

    var isReady: Bool { isOnline && health?.status == "ready" && !isTransitioning }

    // Composer Inputs
    @Published var title: String = "Naam Hai Aaira"
    @Published var caption: String = AirahPresets.blueprints[0].caption
    @Published var lyrics: String = AirahPresets.blueprints[0].lyrics
    @Published var customScore: String = ""
    @Published var instrumental: Bool = false
    @Published var useABC: Bool = false
    @Published var language: String = "hi"

    // Musical Constraints
    @Published var autoDuration: Bool = false
    @Published var duration: Double = 30
    @Published var autoBPM: Bool = false
    @Published var bpm: Double = 130
    @Published var keyscale: String = "C minor"
    @Published var timesignature: String = "4/4"
    @Published var randomSeed: Bool = true
    @Published var seed: Int64 = 42

    // Engine & Diffusion Controls
    @Published var loopDepth: Int = 2
    @Published var streamingMode: Bool = true
    @Published var sampler: String = "ab3"
    @Published var ditSteps: Int = 15
    @Published var cfgScale: Double = 1.0
    @Published var redoFrames: Int = 16

    // Per-Stage LM Sampling Controls
    @Published var planSampling = MusicStageSampling(temperature: 1.0, top_k: 30, top_p: 0.9, repetition_penalty: 1.0, repetition_window: 0)
    @Published var abcSampling = MusicStageSampling(temperature: 0.7, top_k: 30, top_p: 0.9, repetition_penalty: 1.005, repetition_window: 100)
    @Published var musicSampling = MusicStageSampling(temperature: 1.0, top_k: 100, top_p: 0.95, repetition_penalty: 1.2, repetition_window: 50)

    // Live Generation State
    @Published var isGenerating: Bool = false
    @Published var currentStage: String = ""
    @Published var progressSummary: String = ""
    @Published var lmTokPerSec: Double = 0
    @Published var lmTokens: Int = 0
    @Published var ditWindow: Int = 0
    @Published var ditStep: Int = 0
    @Published var ditTotalSteps: Int = 16
    @Published var activePlanMeta: MusicPlanMetadata? = nil
    @Published var activeABC: String = ""
    @Published var errorMessage: String = ""

    // Track Library & Selection
    @Published var tracks: [MusicTrack] = []
    @Published var selectedTrack: MusicTrack? = nil

    let audio = StudioAudioPlayer()

    private var pollTask: Task<Void, Never>?
    private var musicProcess: Process?
    private var activeGenTask: Task<Void, Never>?
    private var surpriseIdx: Int = 0
    private var pollGeneration: UInt64 = 0
    private var consecutiveFailures: Int = 0
    private var offlineScanCounter: Int = 0
    private var lastLibraryModDate: Date? = nil
    private var wasBusyExternally: Bool = false
    private var isAutoAttachedPort: Bool = false
    private let httpSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        cfg.urlCache = nil
        cfg.timeoutIntervalForRequest = 2.5
        cfg.timeoutIntervalForResource = 3.0
        return URLSession(configuration: cfg)
    }()

    var baseURL: String { "http://127.0.0.1:\(port)" }
    var binaryPath: String { "\(BaremetalViewModel.projectRoot)/baremetal" }
    var logPath: String { "/tmp/baremetal-music-server.log" }

    init() {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidate = "\(home)/.mlx-serve/models/ACE-Music/ACE-Music-V1-Flash"
        if FileManager.default.fileExists(atPath: "\(candidate)/config.json") {
            modelPath = candidate
        }
        loadLocalLibraryFromDisk()
        startPolling()
    }

    func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.pollHealth()
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    func refreshNow() async {
        await pollHealth()
    }

    private func probeMusicHealth(port p: Int, timeout: TimeInterval = 2.5) async -> (HealthResponse?, Error?) {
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
            if decoded.engine == "baremetal" && decoded.arch == "acemusic" {
                return (decoded, nil)
            }
            return (nil, nil)
        } catch {
            return (nil, error)
        }
    }

    private func checkLibraryChangedOnDisk() async {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let mdir = "\(home)/.baremetal/music"
        if let attrs = try? FileManager.default.attributesOfItem(atPath: mdir),
           let mod = attrs[.modificationDate] as? Date {
            if lastLibraryModDate == nil {
                lastLibraryModDate = mod
            } else if mod != lastLibraryModDate {
                lastLibraryModDate = mod
                await refreshLibrary()
            }
        }
    }

    private func applyMusicOnline(_ decoded: HealthResponse, onPort activePort: Int) async {
        let wasOffline = !isOnline
        consecutiveFailures = 0
        offlineScanCounter = 0
        if port != activePort {
            port = activePort
            isAutoAttachedPort = (activePort != 8082)
        }
        if health != decoded { health = decoded }
        if !isOnline { isOnline = true }

        let isBusyNow = (decoded.busy == true)
        if wasBusyExternally && !isBusyNow {
            await refreshLibrary()
        }
        wasBusyExternally = isBusyNow

        if decoded.status == "ready" && !isTransitioning {
            if serverNote.hasPrefix("Starting") || serverNote.hasPrefix("Loading") ||
               serverNote.hasPrefix("ACE-Music server stopped") || serverNote.hasPrefix("ACE-Music unloaded") ||
               serverNote.hasPrefix("Unloading") || serverNote.hasPrefix("Launch failed") {
                serverNote = ""
            }
        }
        if wasOffline && decoded.status == "ready" {
            await refreshLibrary()
        }
    }

    func pollHealth() async {
        if RunLoop.current.currentMode == .eventTracking { return }
        await checkLibraryChangedOnDisk()
        if isTransitioning { return }
        let gen = pollGeneration
        let curPort = port

        let (decoded, err) = await probeMusicHealth(port: curPort, timeout: 2.5)
        guard gen == pollGeneration, !isTransitioning else { return }

        if let d = decoded {
            await applyMusicOnline(d, onPort: curPort)
            return
        }

        if let e = err, !BaremetalViewModel.isConnectionRefused(e) {
            consecutiveFailures += 1
            if consecutiveFailures < 2 && isOnline {
                return
            }
        } else {
            consecutiveFailures = 2
        }

        if isOnline { isOnline = false }
        if health != nil { health = nil }
        wasBusyExternally = false

        offlineScanCounter += 1
        var candidates = [8082, 8084, 8083, 8081].filter { $0 != curPort }
        if offlineScanCounter % 4 == 1 {
            let discovered = await Task.detached(priority: .utility) {
                BaremetalViewModel.discoverListeningBaremetalPorts()
            }.value
            guard gen == pollGeneration, !isTransitioning else { return }
            for dp in discovered where dp != curPort && !candidates.contains(dp) {
                candidates.append(dp)
            }
        }
        for cp in candidates {
            let (found, _) = await probeMusicHealth(port: cp, timeout: 0.45)
            guard gen == pollGeneration, !isTransitioning else { return }
            if let fd = found {
                await applyMusicOnline(fd, onPort: cp)
                return
            }
        }
        if isAutoAttachedPort {
            port = 8082
            isAutoAttachedPort = false
        }
    }

    nonisolated private static func stopPortBlocking(port: Int) {
        let script = """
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
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = ["-c", script]
        try? p.run()
        p.waitUntilExit()
    }

    func startMusicServer() {
        guard !isTransitioning else { return }
        guard !modelPath.isEmpty else {
            serverNote = "ACE-Music-V1-Flash weights not found in ~/.mlx-serve/models/ACE-Music/"
            return
        }
        guard FileManager.default.isExecutableFile(atPath: binaryPath) else {
            serverNote = "baremetal binary missing — run make first"
            return
        }
        if let p = musicProcess, p.isRunning {
            p.terminate()
            musicProcess = nil
        }

        let pPort = port
        let bin = binaryPath
        let root = BaremetalViewModel.projectRoot
        let mPath = modelPath
        let lp = logPath

        pollGeneration &+= 1
        isTransitioning = true
        transitionLabel = "Starting ACE-Music on :\(pPort)..."
        serverNote = transitionLabel
        isOnline = false
        health = nil

        Task.detached(priority: .userInitiated) { [weak self] in
            Self.stopPortBlocking(port: pPort)

            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: bin)
            proc.currentDirectoryURL = URL(fileURLWithPath: root)
            proc.arguments = [
                "--model", mPath,
                "--serve",
                "--host", "127.0.0.1",
                "--port", "\(pPort)",
                "--ctx", "16384",
                "--keep-alive", "300"
            ]
            FileManager.default.createFile(atPath: lp, contents: nil)
            if let fh = FileHandle(forWritingAtPath: lp) {
                fh.truncateFile(atOffset: 0)
                proc.standardOutput = fh
                proc.standardError = fh
            }
            do {
                try proc.run()
                await MainActor.run {
                    self?.musicProcess = proc
                    self?.serverNote = "Starting ACE-Music engine on :\(pPort)..."
                }
            } catch {
                await MainActor.run {
                    self?.serverNote = "Launch failed: \(error.localizedDescription)"
                }
            }
            try? await Task.sleep(nanoseconds: 600_000_000)
            await MainActor.run {
                self?.isTransitioning = false
                self?.transitionLabel = ""
                self?.pollGeneration &+= 1
            }
            await self?.pollHealth()
        }
    }

    func stopMusicServer(silent: Bool = false) {
        guard !isTransitioning else { return }
        if let p = musicProcess, p.isRunning {
            p.terminate()
            musicProcess = nil
        }
        let pPort = port
        pollGeneration &+= 1
        isTransitioning = true
        transitionLabel = "Unloading ACE-Music..."
        isOnline = false
        health = nil
        if !silent { serverNote = "Unloading ACE-Music on :\(pPort)..." }

        Task.detached(priority: .userInitiated) { [weak self] in
            Self.stopPortBlocking(port: pPort)
            await MainActor.run {
                self?.isOnline = false
                self?.health = nil
                self?.isTransitioning = false
                self?.transitionLabel = ""
                self?.pollGeneration &+= 1
                if !silent { self?.serverNote = "ACE-Music unloaded — RAM freed (app still running)" }
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
            await self?.pollHealth()
        }
    }

    // MARK: - Presets & Helpers

    func applyBlueprint(_ bp: AirahBlueprint) {
        title = bp.name
        caption = bp.caption
        if !bp.lyrics.isEmpty { lyrics = bp.lyrics }
        autoBPM = false
        bpm = bp.bpm
        keyscale = bp.key
        timesignature = bp.timeSig
        language = bp.language
        instrumental = false
    }

    func surpriseMe() {
        let ex = AirahPresets.surpriseExamples[surpriseIdx % AirahPresets.surpriseExamples.count]
        surpriseIdx += 1
        title = ex.title
        caption = ex.caption
        lyrics = ex.lyrics
        language = ex.lang
        instrumental = (ex.lang == "zxx")
        autoBPM = false
        bpm = ex.bpm
        keyscale = ex.key
        timesignature = "4/4"
    }

    func resetSamplingDefaults() {
        planSampling  = MusicStageSampling(temperature: 1.0, top_k: 30,  top_p: 0.9,  repetition_penalty: 1.0,   repetition_window: 0)
        abcSampling   = MusicStageSampling(temperature: 0.7, top_k: 30,  top_p: 0.9,  repetition_penalty: 1.005, repetition_window: 100)
        musicSampling = MusicStageSampling(temperature: 1.0, top_k: 100, top_p: 0.95, repetition_penalty: 1.2,   repetition_window: 50)
        loopDepth = 2
        sampler = "ab3"
        ditSteps = 15
        cfgScale = 1.0
        redoFrames = 16
        streamingMode = true
    }

    func loadTrackSettingsIntoComposer(_ t: MusicTrack) {
        title = t.title
        caption = t.caption
        lyrics = t.lyrics
        if let s = t.seed { randomSeed = false; seed = s }
        if let b = t.metadata?.bpm, let bv = Double(b), bv > 0 { autoBPM = false; bpm = bv }
        if let k = t.metadata?.keyscale { keyscale = k }
        if let ts = t.metadata?.timesignature { timesignature = ts }
        if let l = t.metadata?.language { language = l }
        if let d = t.loop_depth { loopDepth = d }
        if let st = t.dit_steps { ditSteps = st }
        if let cfg = t.cfg_scale { cfgScale = cfg }
        if let sp = t.sampler, !sp.isEmpty { sampler = sp }
        if let rd = t.redo { redoFrames = rd }
    }

    // MARK: - Generation (Live SSE Streaming)

    func generate() {
        guard !isGenerating else { return }
        guard isOnline, health?.status == "ready" else {
            errorMessage = "Start the ACE-Music engine first (top-right button)."
            return
        }
        guard !caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            errorMessage = "Please enter a style caption."
            return
        }

        errorMessage = ""
        isGenerating = true
        currentStage = "connecting"
        progressSummary = "Starting ACE-Music pipeline..."
        lmTokPerSec = 0
        lmTokens = 0
        ditWindow = 0
        ditStep = 0
        ditTotalSteps = ditSteps + (sampler == "ab3" ? 1 : 0)
        activePlanMeta = nil
        activeABC = ""

        let usedSeed: Int64 = randomSeed ? Int64.random(in: 1...2_147_483_647) : seed
        if randomSeed { seed = usedSeed }

        let payload: [String: Any] = [
            "title": title.trimmingCharacters(in: .whitespacesAndNewlines),
            "caption": caption,
            "lyrics": instrumental ? "[Instrumental]" : lyrics,
            "score": customScore,
            "use_abc": useABC,
            "generate_music": true,
            "instrumental": instrumental,
            "streaming": streamingMode,
            "duration": autoDuration ? 0.0 : duration,
            "bpm": autoBPM ? 0.0 : bpm,
            "keyscale": keyscale,
            "timesignature": timesignature,
            "language": language,
            "seed": usedSeed,
            "loop_depth": loopDepth,
            "sampler": sampler,
            "dit_steps": ditSteps,
            "cfg_scale": cfgScale,
            "redo": redoFrames,
            "stream": true,
            "sampling": [
                "plan": [
                    "temperature": planSampling.temperature,
                    "top_k": planSampling.top_k,
                    "top_p": planSampling.top_p,
                    "repetition_penalty": planSampling.repetition_penalty,
                    "repetition_window": planSampling.repetition_window
                ],
                "abc": [
                    "temperature": abcSampling.temperature,
                    "top_k": abcSampling.top_k,
                    "top_p": abcSampling.top_p,
                    "repetition_penalty": abcSampling.repetition_penalty,
                    "repetition_window": abcSampling.repetition_window
                ],
                "music": [
                    "temperature": musicSampling.temperature,
                    "top_k": musicSampling.top_k,
                    "top_p": musicSampling.top_p,
                    "repetition_penalty": musicSampling.repetition_penalty,
                    "repetition_window": musicSampling.repetition_window
                ]
            ]
        ]

        activeGenTask = Task {
            await runSSEGeneration(payload: payload)
        }
    }

    func cancelGeneration() {
        activeGenTask?.cancel()
        audio.stopAll()
        isGenerating = false
        currentStage = ""
        progressSummary = "Cancelled"
        Task {
            guard let url = URL(string: "\(baseURL)/v1/music/cancel") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            _ = try? await URLSession.shared.data(for: req)
        }
    }

    private func runSSEGeneration(payload: [String: Any]) async {
        defer { isGenerating = false }
        guard let url = URL(string: "\(baseURL)/v1/music/generate"),
              let bodyData = try? JSONSerialization.data(withJSONObject: payload) else {
            errorMessage = "Invalid request payload"
            return
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 900
        req.httpBody = bodyData

        var startedLiveStream = false
        var currentEvent = ""

        do {
            let (bytes, resp) = try await URLSession.shared.bytes(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode != 200 {
                errorMessage = "HTTP \(http.statusCode) from music server"
                return
            }

            for try await line in bytes.lines {
                if Task.isCancelled { break }
                if line.hasPrefix("event: ") {
                    currentEvent = String(line.dropFirst(7))
                } else if line.hasPrefix("data: ") {
                    let jsonStr = String(line.dropFirst(6))
                    guard let data = jsonStr.data(using: .utf8) else { continue }
                    handleSSE(event: currentEvent, data: data, startedLiveStream: &startedLiveStream)
                }
            }
        } catch {
            if !Task.isCancelled {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func handleSSE(event: String, data: Data, startedLiveStream: inout Bool) {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        switch event {
        case "stage":
            let st = obj["stage"] as? String ?? ""
            currentStage = st
            switch st {
            case "plan": progressSummary = "Stage 1/4 · Planning song structure (YAML)..."
            case "abc": progressSummary = "Stage 2/4 · Composing ABC musical score..."
            case "music": progressSummary = "Stage 3/4 · Generating 25 Hz semantic music tokens..."
            case "dit": progressSummary = "Stage 4/4 · Rendering DiT audio latents (Window \(ditWindow + 1))..."
            case "decode": progressSummary = "Stage 4/4 · Spectral Audio Decoder + 48 kHz iSTFT..."
            default: progressSummary = st
            }

        case "metadata":
            if let meta = try? JSONDecoder().decode(MusicPlanMetadata.self, from: data) {
                activePlanMeta = meta
            }

        case "abc":
            if let a = obj["abc"] as? String {
                activeABC = a
            }

        case "lm_progress":
            let st = obj["stage"] as? String ?? ""
            let toks = obj["tokens"] as? Int ?? 0
            let tps = obj["tok_s"] as? Double ?? 0
            lmTokens = toks
            lmTokPerSec = tps
            if st == "music" {
                let secGen = Double(toks) / 25.0
                progressSummary = String(format: "LM Music · %d frames (%.1fs) · %.0f tok/s (%.1fx RT)",
                                         toks, secGen, tps, tps / 25.0)
            } else {
                progressSummary = String(format: "LM %@ · %d tok · %.0f tok/s", st.uppercased(), toks, tps)
            }

        case "dit_progress":
            let w = obj["window"] as? Int ?? 0
            let s = obj["step"] as? Int ?? 0
            let tot = obj["total_steps"] as? Int ?? 16
            ditWindow = w
            ditStep = s
            ditTotalSteps = tot
            progressSummary = "DiT Window \(w + 1) · Step \(s)/\(tot) (\(sampler.uppercased()))"

        case "audio_chunk":
            if let b64 = obj["pcm16_b64"] as? String {
                if !startedLiveStream {
                    startedLiveStream = true
                    audio.beginLiveStream(trackID: "live", title: title.isEmpty ? "Live Stream" : title)
                }
                audio.appendLivePCM16(base64: b64)
            }

        case "done":
            if let track = try? JSONDecoder().decode(MusicTrack.self, from: data) {
                selectedTrack = track
                activePlanMeta = track.metadata
                if let a = track.abc, !a.isEmpty { activeABC = a }
                tracks.removeAll { $0.id == track.id }
                tracks.insert(track, at: 0)
                let rtfStr = track.rtf.map { String(format: "%.2fx RTF", $0) } ?? ""
                progressSummary = String(format: "Done · %.1fs mastered 24-bit WAV · %@", track.duration_sec, rtfStr)
                currentStage = "done"
                if let wp = track.wav_path {
                    if startedLiveStream {
                        audio.finishLiveStreamAndLoad(wavPath: wp, trackID: track.id, title: track.title, keepPlaying: true)
                    } else {
                        audio.loadFile(path: wp, trackID: track.id, title: track.title, autoplay: true)
                    }
                }
            }

        case "cancelled":
            progressSummary = "Generation cancelled"
            currentStage = ""

        case "error":
            errorMessage = obj["error"] as? String ?? "Unknown generation error"
            currentStage = "error"

        default:
            break
        }
    }

    // MARK: - Library Management & Export

    func loadLocalLibraryFromDisk() {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let mdir = "\(home)/.baremetal/music"
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: mdir) else { return }
        var loaded: [MusicTrack] = []
        for name in entries.sorted(by: >) {
            let mp = "\(mdir)/\(name)/meta.json"
            if let data = try? Data(contentsOf: URL(fileURLWithPath: mp)),
               let t = try? JSONDecoder().decode(MusicTrack.self, from: data) {
                loaded.append(t)
            }
        }
        tracks = loaded
        if selectedTrack == nil, let first = loaded.first {
            selectedTrack = first
            activePlanMeta = first.metadata
            activeABC = first.abc ?? ""
        }
    }

    func refreshLibrary() async {
        guard isOnline, let url = URL(string: "\(baseURL)/v1/music/library") else {
            loadLocalLibraryFromDisk()
            return
        }
        do {
            var req = URLRequest(url: url)
            req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            let (data, _) = try await httpSession.data(for: req)
            let resp = try JSONDecoder().decode(MusicLibraryResponse.self, from: data)
            tracks = resp.tracks
        } catch {
            loadLocalLibraryFromDisk()
        }
    }

    func deleteTrack(_ track: MusicTrack) {
        if audio.activeTrackID == track.id { audio.stopAll() }
        tracks.removeAll { $0.id == track.id }
        if selectedTrack?.id == track.id { selectedTrack = tracks.first }

        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let dir = "\(home)/.baremetal/music/\(track.id)"
        try? FileManager.default.removeItem(atPath: dir)
    }

    func exportTrack(_ track: MusicTrack, format: String) {
        guard let srcWav = track.wav_path, FileManager.default.fileExists(atPath: srcWav) else { return }
        let safeTitle = track.title
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let baseName = safeTitle.isEmpty ? track.id : safeTitle

        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(baseName).\(format)"
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let dest = panel.url else { return }

        if format == "wav" {
            try? FileManager.default.removeItem(at: dest)
            try? FileManager.default.copyItem(atPath: srcWav, toPath: dest.path)
            NSWorkspace.shared.activateFileViewerSelecting([dest])
            return
        }

        // MP3 (320k) or FLAC (24-bit) via Homebrew ffmpeg
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        if format == "mp3" {
            proc.arguments = ["-y", "-loglevel", "error", "-i", srcWav, "-codec:a", "libmp3lame", "-b:a", "320k", dest.path]
        } else {
            proc.arguments = ["-y", "-loglevel", "error", "-i", srcWav, "-codec:a", "flac", "-sample_fmt", "s32", dest.path]
        }
        try? proc.run()
        proc.waitUntilExit()
        if FileManager.default.fileExists(atPath: dest.path) {
            NSWorkspace.shared.activateFileViewerSelecting([dest])
        }
    }

    func revealInFinder(_ track: MusicTrack) {
        guard let wp = track.wav_path else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: wp)])
    }
}
