import AppKit
import Foundation
import SwiftUI

// MARK: - Studio Window Controller (Keeps Menu Bar Pill + Real macOS Window)

@MainActor
final class StudioWindowManager: NSObject, NSWindowDelegate {
    static let shared = StudioWindowManager()
    private var window: NSWindow?

    func open(llmVM: BaremetalViewModel, musicVM: MusicStudioViewModel, initialTab: StudioTab = .music) {
        if let existing = window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.setActivationPolicy(.regular)
            if let icon = BaremetalAppState.appIcon {
                NSApp.applicationIconImage = icon
            }
            NSApp.activate(ignoringOtherApps: true)
            NotificationCenter.default.post(name: .studioSelectTab, object: initialTab)
            return
        }

        let rootView = StudioWindowView(llmVM: llmVM, musicVM: musicVM, initialTab: initialTab)
        let hosting = NSHostingController(rootView: rootView)
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let win = NSWindow(
            contentRect: screenFrame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.title = "baremetal Studio — M1 Ultra Native Metal Engine"
        win.titlebarAppearsTransparent = true
        win.titleVisibility = .hidden
        win.backgroundColor = NSColor(red: 0.055, green: 0.06, blue: 0.075, alpha: 1.0)
        win.minSize = NSSize(width: 1080, height: 720)
        win.collectionBehavior = [.fullScreenPrimary]
        win.contentViewController = hosting
        win.delegate = self
        win.isReleasedWhenClosed = false
        if !win.setFrameUsingName("BaremetalStudioWindowV2") {
            win.setFrame(screenFrame, display: true)
        }
        win.setFrameAutosaveName("BaremetalStudioWindowV2")
        window = win

        NSApp.setActivationPolicy(.regular)
        if let icon = BaremetalAppState.appIcon {
            NSApp.applicationIconImage = icon
        }
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func windowWillClose(_ notification: Notification) {
        // Return gracefully to accessory mode while Menu Bar pill stays alive
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            if self.window?.isVisible != true {
                NSApp.setActivationPolicy(.accessory)
            }
        }
    }
}

enum StudioTab: String, CaseIterable {
    case music = "Music Studio"
    case llm = "LLM Engine"
}

extension Notification.Name {
    static let studioSelectTab = Notification.Name("baremetal.studio.selectTab")
}

// MARK: - Main Studio Window View

struct StudioWindowView: View {
    @ObservedObject var llmVM: BaremetalViewModel
    @ObservedObject var musicVM: MusicStudioViewModel
    @State private var selectedTab: StudioTab

    init(llmVM: BaremetalViewModel, musicVM: MusicStudioViewModel, initialTab: StudioTab = .music) {
        self.llmVM = llmVM
        self.musicVM = musicVM
        _selectedTab = State(initialValue: initialTab)
    }

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider().background(BMTheme.border)
            if selectedTab == .music {
                MusicStudioWorkspace(vm: musicVM)
            } else {
                LLMDashboardWorkspace(vm: llmVM)
            }
        }
        .background(BMTheme.bg)
        .preferredColorScheme(.dark)
        .onReceive(NotificationCenter.default.publisher(for: .studioSelectTab)) { note in
            if let tab = note.object as? StudioTab {
                selectedTab = tab
            }
        }
    }

    private var topHeaderBar: some View {
        HStack(spacing: 16) {
            // Brand
            HStack(spacing: 8) {
                if let icon = BaremetalAppState.appIcon {
                    Image(nsImage: icon)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: 28, height: 28)
                } else {
                    Image(systemName: "waveform.circle.fill")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(
                            LinearGradient(colors: [BMTheme.accent, Color(red: 1.0, green: 0.48, blue: 0.22)],
                                           startPoint: .topLeading, endPoint: .bottomTrailing)
                        )
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("baremetal studio")
                        .font(.system(size: 13.5, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary)
                    Text("APPLE SILICON METAL 3.0 · ZERO PYTHON")
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                }
            }

            // Tab Switcher
            HStack(spacing: 4) {
                tabButton(.music, icon: "music.note.list")
                tabButton(.llm, icon: "cpu")
            }
            .padding(3)
            .background(Color.white.opacity(0.05))
            .cornerRadius(9)

            Spacer()

            // Unified Memory Pill
            HStack(spacing: 8) {
                VStack(alignment: .trailing, spacing: 1) {
                    Text(String(format: "%.1f / %.0f GB RAM", llmVM.memory.usedGB, llmVM.memory.totalGB))
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.08))
                            RoundedRectangle(cornerRadius: 2)
                                .fill(llmVM.memory.usedFraction > 0.85 ? BMTheme.amber : BMTheme.accent)
                                .frame(width: max(2, g.size.width * llmVM.memory.usedFraction))
                        }
                    }
                    .frame(width: 96, height: 4)
                }
            }

            // Live Dual Engine Controls
            engineStatusPill(
                label: "LLM :\(String(llmVM.port))",
                sublabel: llmVM.isOnline ? (llmVM.health?.arch_label ?? llmVM.health?.model) : nil,
                online: llmVM.isOnline,
                transitioning: llmVM.isTransitioning,
                busy: llmVM.health?.busy == true,
                status: llmVM.isTransitioning ? "wait" : (llmVM.health?.status ?? "off"),
                accent: BMTheme.accent
            ) {
                if llmVM.isOnline { llmVM.unloadModel() } else { llmVM.startOrSwitchServer() }
            }

            engineStatusPill(
                label: "ACE-Music :\(String(musicVM.port))",
                sublabel: nil,
                online: musicVM.isOnline,
                transitioning: musicVM.isTransitioning,
                busy: musicVM.isGenerating || musicVM.health?.busy == true,
                status: musicVM.isTransitioning ? "wait" : (musicVM.health?.status ?? "off"),
                accent: Color(red: 1.0, green: 0.48, blue: 0.22)
            ) {
                if musicVM.isOnline { musicVM.stopMusicServer() } else { musicVM.startMusicServer() }
            }
        }
        .padding(.leading, 80)
        .padding(.trailing, 18)
        .padding(.top, 10)
        .padding(.bottom, 10)
        .background(Color(red: 0.07, green: 0.075, blue: 0.095))
    }

    private func tabButton(_ tab: StudioTab, icon: String) -> some View {
        let active = (selectedTab == tab)
        return Button(action: { selectedTab = tab }) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                Text(tab.rawValue)
                    .font(.system(size: 11.5, weight: .semibold))
            }
            .foregroundColor(active ? .black : BMTheme.textMuted)
            .padding(.horizontal, 12)
            .padding(.vertical, 5)
            .background(active ? Color.white : Color.clear)
            .cornerRadius(6.5)
        }
        .buttonStyle(BMInteractiveButtonStyle())
    }

    private func engineStatusPill(label: String, sublabel: String?, online: Bool, transitioning: Bool, busy: Bool, status: String, accent: Color, toggle: @escaping () -> Void) -> some View {
        let dotColor: Color = transitioning ? BMTheme.amber :
            (!online ? BMTheme.textMuted.opacity(0.5) :
                (busy ? BMTheme.cyan : (status == "ready" ? BMTheme.green : (status == "error" ? BMTheme.red : BMTheme.amber))))
        let badge: String = transitioning ? "WAIT" : (!online ? "START" : (busy ? "BUSY" : status.uppercased()))
        return Button(action: toggle) {
            HStack(spacing: 6) {
                if transitioning || (online && (status == "loading" || status == "warming")) {
                    ProgressView().controlSize(.mini).scaleEffect(0.65).frame(width: 8, height: 8)
                } else {
                    Circle().fill(dotColor).frame(width: 7, height: 7)
                }
                Text(label)
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(BMTheme.textPrimary)
                if let sub = sublabel, !sub.isEmpty {
                    Text(sub)
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                        .lineLimit(1)
                }
                Text(badge)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundColor(online || transitioning ? accent : BMTheme.green)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5.5)
            .background(Color.white.opacity(0.06))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke((online || transitioning) ? accent.opacity(0.45) : BMTheme.border, lineWidth: 1))
            .cornerRadius(8)
        }
        .buttonStyle(BMInteractiveButtonStyle())
        .disabled(transitioning)
        .help(online ? "Click to unload \(label) model & free GPU/RAM (keeps app running)" : "Click to start \(label)")
    }
}

// MARK: - Music Studio Workspace (ACE-Music-V1-Flash + Airah Blueprints)

struct MusicStudioWorkspace: View {
    @ObservedObject var vm: MusicStudioViewModel
    @State private var rightTab: RightInspectorTab = .library
    @State private var showSamplingControls: Bool = false
    @State private var showCustomABC: Bool = false
    @State private var activeSamplingStage: Int = 2 // 0=plan, 1=abc, 2=music

    enum RightInspectorTab: String, CaseIterable {
        case library = "Library"
        case analysis = "Analysis"
        case abc = "ABC Score"
    }

    var body: some View {
        VStack(spacing: 0) {
            // 3-Column Studio Body
            HStack(spacing: 0) {
                composerColumn
                    .frame(minWidth: 380, idealWidth: 460, maxWidth: .infinity)
                Divider().background(BMTheme.border)
                controlsColumn
                    .frame(width: 370)
                Divider().background(BMTheme.border)
                inspectorColumn
                    .frame(minWidth: 340, idealWidth: 400, maxWidth: 460)
            }
            .frame(maxHeight: .infinity)

            Divider().background(BMTheme.border)
            StudioTransportDeck(vm: vm, player: vm.audio)
        }
    }

    // MARK: Left Column — Airah Blueprints + Caption + Lyrics

    private var composerColumn: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                // 3-State Reactive ACE-Music Engine Banner
                if !vm.isOnline || vm.isTransitioning {
                    HStack(spacing: 10) {
                        if vm.isTransitioning {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: "bolt.horizontal.circle.fill")
                                .font(.system(size: 16))
                                .foregroundColor(Color(red: 1.0, green: 0.48, blue: 0.22))
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(vm.isTransitioning ? vm.transitionLabel : "ACE-Music-V1-Flash Engine Offline")
                                .font(.system(size: 11.5, weight: .bold))
                                .foregroundColor(BMTheme.textPrimary)
                            Text(vm.serverNote.isEmpty ? "Runs natively on Metal 3.0 (~8.3 GB RAM, port :\(vm.port)) alongside your LLM." : vm.serverNote)
                                .font(.system(size: 10))
                                .foregroundColor(BMTheme.textMuted)
                        }
                        Spacer()
                        Button(action: { vm.startMusicServer() }) {
                            Text("Start Engine")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundColor(.black)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(Color(red: 1.0, green: 0.55, blue: 0.25))
                                .cornerRadius(7)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                        .disabled(vm.isTransitioning)
                    }
                    .padding(11)
                    .background(Color(red: 1.0, green: 0.48, blue: 0.22).opacity(0.11))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color(red: 1.0, green: 0.48, blue: 0.22).opacity(0.35), lineWidth: 1))
                    .cornerRadius(10)
                } else if vm.health?.status == "loading" || vm.health?.status == "warming" {
                    HStack(spacing: 10) {
                        ProgressView().controlSize(.small)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("ACE-Music-V1-Flash \((vm.health?.status ?? "loading").uppercased()) on :\(vm.port)")
                                .font(.system(size: 11.5, weight: .bold))
                                .foregroundColor(BMTheme.amber)
                            Text(vm.health?.stage ?? "Mapping safetensors & compiling Metal 3.0 kernels...")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundColor(BMTheme.textMuted)
                                .lineLimit(2)
                        }
                        Spacer()
                    }
                    .padding(11)
                    .background(BMTheme.amber.opacity(0.10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.amber.opacity(0.35), lineWidth: 1))
                    .cornerRadius(10)
                } else {
                    HStack(spacing: 8) {
                        Circle().fill((vm.isGenerating || vm.health?.busy == true) ? BMTheme.cyan : BMTheme.green).frame(width: 7, height: 7)
                        Text("ACE-Music-V1-Flash \((vm.isGenerating || vm.health?.busy == true) ? "GENERATING" : "READY")")
                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textPrimary)
                        Text(String(format: "· %.1f GB · %@ · :%d",
                                    vm.health?.core_gb ?? 0,
                                    (vm.health?.residency_active == true) ? "RESIDENT" : "IDLE",
                                    vm.port))
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                        Button(action: { vm.stopMusicServer() }) {
                            Label("Unload", systemImage: "eject.fill")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .foregroundColor(BMTheme.red)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3.5)
                                .background(BMTheme.red.opacity(0.14))
                                .cornerRadius(5)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                        .disabled(vm.isTransitioning)
                        .help("Unload ACE-Music model & free ~8.3 GB RAM (keeps app running)")
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 7.5)
                    .background(BMTheme.green.opacity(0.08))
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.green.opacity(0.28), lineWidth: 1))
                    .cornerRadius(9)
                }

                // Airah Blueprints Strip
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("AIRAH CLUB-POP BLUEPRINTS", systemImage: "sparkles")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                        Button(action: { vm.surpriseMe() }) {
                            Label("Surprise Me", systemImage: "dice")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundColor(BMTheme.accent)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3.5)
                                .background(BMTheme.accent.opacity(0.12))
                                .cornerRadius(6)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                    }

                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 7) {
                            ForEach(AirahPresets.blueprints) { bp in
                                Button(action: { vm.applyBlueprint(bp) }) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack(spacing: 4) {
                                            Circle().fill(bp.accent).frame(width: 6, height: 6)
                                            Text(bp.code)
                                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                                .foregroundColor(bp.accent)
                                        }
                                        Text(bp.name)
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundColor(BMTheme.textPrimary)
                                        Text(bp.subtitle)
                                            .font(.system(size: 9))
                                            .foregroundColor(BMTheme.textMuted)
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 7)
                                    .background(BMTheme.card)
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(bp.accent.opacity(0.32), lineWidth: 1))
                                    .cornerRadius(8)
                                }
                                .buttonStyle(BMInteractiveButtonStyle())
                            }
                        }
                    }
                }

                // Track Title
                VStack(alignment: .leading, spacing: 5) {
                    Text("TRACK TITLE")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                    TextField("Untitled Track", text: $vm.title)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13, weight: .semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(BMTheme.card)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(BMTheme.border, lineWidth: 1))
                        .cornerRadius(8)
                }

                // Style Caption + Quick Style Chips
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("STYLE & PRODUCTION CAPTION")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                        Text("\(vm.caption.count) chars")
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                    }
                    TextEditor(text: $vm.caption)
                        .font(.system(size: 12))
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .frame(minHeight: 105, maxHeight: 140)
                        .background(BMTheme.card)
                        .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.border, lineWidth: 1))
                        .cornerRadius(9)

                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 5) {
                            ForEach(AirahPresets.styleChips, id: \.self) { chip in
                                Button(action: {
                                    if vm.caption.isEmpty { vm.caption = chip }
                                    else if !vm.caption.localizedCaseInsensitiveContains(chip) { vm.caption += ", \(chip)" }
                                }) {
                                    Text("+ \(chip)")
                                        .font(.system(size: 9.5, weight: .medium))
                                        .foregroundColor(BMTheme.textMuted)
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 3.5)
                                        .background(Color.white.opacity(0.05))
                                        .cornerRadius(5)
                                }
                                .buttonStyle(BMInteractiveButtonStyle())
                            }
                        }
                    }
                }

                // Lyrics + Section Cue Chips
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("LYRICS & SECTION CUES")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                        Spacer()
                        Toggle("Instrumental", isOn: $vm.instrumental)
                            .toggleStyle(.switch)
                            .controlSize(.mini)
                            .font(.system(size: 10.5, weight: .medium))
                    }

                    if !vm.instrumental {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 5) {
                                ForEach(AirahPresets.lyricTags, id: \.self) { tag in
                                    Button(action: {
                                        if !vm.lyrics.isEmpty && !vm.lyrics.hasSuffix("\n") { vm.lyrics += "\n" }
                                        vm.lyrics += "\(tag)\n"
                                    }) {
                                        Text(tag)
                                            .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                            .foregroundColor(BMTheme.accent.opacity(0.9))
                                            .padding(.horizontal, 7)
                                            .padding(.vertical, 3.5)
                                            .background(BMTheme.accent.opacity(0.10))
                                            .cornerRadius(5)
                                    }
                                    .buttonStyle(BMInteractiveButtonStyle())
                                }
                            }
                        }

                        TextEditor(text: $vm.lyrics)
                            .font(.system(size: 12, design: .monospaced))
                            .scrollContentBackground(.hidden)
                            .padding(8)
                            .frame(minHeight: 210, maxHeight: 320)
                            .background(BMTheme.card)
                            .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.border, lineWidth: 1))
                            .cornerRadius(9)
                    } else {
                        Text("Instrumental mode enabled — LM will compose a pure instrumental track with language code zxx.")
                            .font(.system(size: 11))
                            .foregroundColor(BMTheme.textMuted)
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(BMTheme.card)
                            .cornerRadius(9)
                    }
                }

                // Optional Custom ABC Cover Score
                DisclosureGroup(isExpanded: $showCustomABC) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Paste ABC notation to guide melody/chords (Cover mode), or leave empty.")
                            .font(.system(size: 10))
                            .foregroundColor(BMTheme.textMuted)
                        TextEditor(text: $vm.customScore)
                            .font(.system(size: 11, design: .monospaced))
                            .scrollContentBackground(.hidden)
                            .padding(6)
                            .frame(height: 90)
                            .background(Color.black.opacity(0.25))
                            .cornerRadius(7)
                    }
                    .padding(.top, 6)
                } label: {
                    HStack {
                        Image(systemName: "music.quarternote.3")
                            .foregroundColor(BMTheme.purple)
                        Text("Custom ABC Cover Score (Optional)")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(BMTheme.textPrimary)
                    }
                }
                .padding(10)
                .background(BMTheme.card)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.border, lineWidth: 1))
                .cornerRadius(9)
            }
            .padding(16)
        }
    }

    // MARK: Center Column — Musical Constraints, DiT/LM Settings, Generate CTA

    private var controlsColumn: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Section 1: Musical Constraints
                    studioCard("MUSICAL CONSTRAINTS", icon: "metronome") {
                        VStack(spacing: 10) {
                            // Duration
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Duration")
                                        .font(.system(size: 11, weight: .medium))
                                    Spacer()
                                    Toggle("Auto", isOn: $vm.autoDuration)
                                        .toggleStyle(.checkbox)
                                        .font(.system(size: 10.5))
                                    Text(vm.autoDuration ? "LM Auto" : "\(Int(vm.duration))s")
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundColor(BMTheme.accent)
                                        .frame(width: 54, alignment: .trailing)
                                }
                                Slider(value: $vm.duration, in: 15...240, step: 5)
                                    .disabled(vm.autoDuration)
                                    .controlSize(.small)
                            }

                            // BPM
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Tempo (BPM)")
                                        .font(.system(size: 11, weight: .medium))
                                    Spacer()
                                    Toggle("Auto", isOn: $vm.autoBPM)
                                        .toggleStyle(.checkbox)
                                        .font(.system(size: 10.5))
                                    Text(vm.autoBPM ? "Auto" : "\(Int(vm.bpm))")
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundColor(BMTheme.accent)
                                        .frame(width: 54, alignment: .trailing)
                                }
                                Slider(value: $vm.bpm, in: 60...200, step: 1)
                                    .disabled(vm.autoBPM)
                                    .controlSize(.small)
                            }

                            // Key & Time Signature
                            HStack(alignment: .top, spacing: 8) {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text("Key / Scale")
                                        .font(.system(size: 10))
                                        .foregroundColor(BMTheme.textMuted)
                                    BMSelectDropdown(
                                        selection: $vm.keyscale,
                                        options: AirahPresets.keys.map { BMSelectOption(value: $0, label: $0.isEmpty ? "Auto" : $0) },
                                        compact: true
                                    )
                                }
                                VStack(alignment: .leading, spacing: 3) {
                                    Text("Time Sig")
                                        .font(.system(size: 10))
                                        .foregroundColor(BMTheme.textMuted)
                                    BMSelectDropdown(
                                        selection: $vm.timesignature,
                                        options: AirahPresets.timeSignatures.map { BMSelectOption(value: $0, label: $0.isEmpty ? "Auto" : $0) },
                                        compact: true
                                    )
                                }
                            }

                            // Language
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Vocal Language")
                                    .font(.system(size: 10))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSelectDropdown(
                                    selection: $vm.language,
                                    options: AirahPresets.languages.map { BMSelectOption(value: $0.code, label: $0.label) },
                                    compact: true
                                )
                            }

                            // Seed
                            HStack(spacing: 6) {
                                Text("Seed")
                                    .font(.system(size: 11, weight: .medium))
                                Toggle("Random", isOn: $vm.randomSeed)
                                    .toggleStyle(.checkbox)
                                    .font(.system(size: 10.5))
                                Spacer()
                                TextField("42", value: $vm.seed, format: .number)
                                    .textFieldStyle(.roundedBorder)
                                    .font(.system(size: 11, design: .monospaced))
                                    .frame(width: 90)
                                    .disabled(vm.randomSeed)
                                Button(action: { vm.randomSeed = false; vm.seed = Int64.random(in: 1...999999) }) {
                                    Image(systemName: "dice.fill")
                                        .font(.system(size: 11))
                                }
                                .buttonStyle(BMInteractiveButtonStyle())
                                .foregroundColor(BMTheme.accent)
                            }
                        }
                    }

                    // Section 2: ACE-Music Engine & Diffusion Controls
                    studioCard("ENGINE & DIT DIFFUSION", icon: "slider.horizontal.3") {
                        VStack(spacing: 10) {
                            // Loop Depth
                            VStack(alignment: .leading, spacing: 4) {
                                Text("LM Loop Depth")
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSegmentedControl(selection: $vm.loopDepth, options: [
                                    BMSelectOption(value: 1, label: "1 (Fast)"),
                                    BMSelectOption(value: 2, label: "2 (Default)"),
                                    BMSelectOption(value: 3, label: "3 (Deep)"),
                                ])
                            }

                            // Streaming vs Whole-Song + ABC toggle
                            HStack {
                                Toggle("Live Streaming", isOn: $vm.streamingMode)
                                    .toggleStyle(.switch)
                                    .controlSize(.mini)
                                    .font(.system(size: 10.5))
                                Spacer()
                                Toggle("Generate ABC", isOn: $vm.useABC)
                                    .toggleStyle(.switch)
                                    .controlSize(.mini)
                                    .font(.system(size: 10.5))
                            }

                            // Sampler
                            VStack(alignment: .leading, spacing: 4) {
                                Text("ODE Sampler")
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundColor(BMTheme.textMuted)
                                BMSegmentedControl(selection: $vm.sampler, options: [
                                    BMSelectOption(value: "ab3", label: "AB3"),
                                    BMSelectOption(value: "euler16", label: "Euler16"),
                                    BMSelectOption(value: "euler50", label: "Euler50"),
                                    BMSelectOption(value: "euler", label: "Euler"),
                                ]) { v in
                                    if v == "ab3" { vm.ditSteps = 15 }
                                    else if v == "euler16" { vm.ditSteps = 16 }
                                    else if v == "euler50" { vm.ditSteps = 50 }
                                }
                            }

                            // DiT Steps
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text("DiT Flow Steps")
                                        .font(.system(size: 11, weight: .medium))
                                    Spacer()
                                    Text("\(vm.ditSteps)")
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundColor(BMTheme.accent)
                                }
                                Slider(value: Binding(get: { Double(vm.ditSteps) }, set: { vm.ditSteps = Int($0) }),
                                       in: 4...60, step: 1)
                                .controlSize(.small)
                            }

                            // CFG / APG Scale
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text("CFG / APG Guidance")
                                        .font(.system(size: 11, weight: .medium))
                                    Spacer()
                                    Text(String(format: "%.1f", vm.cfgScale))
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundColor(vm.cfgScale > 1.05 ? BMTheme.amber : BMTheme.textMuted)
                                }
                                Slider(value: $vm.cfgScale, in: 1.0...12.0, step: 0.5)
                                    .controlSize(.small)
                            }

                            // Streaming Window Redo
                            if vm.streamingMode {
                                HStack {
                                    Text("Window Overlap Redo")
                                        .font(.system(size: 11, weight: .medium))
                                    Spacer()
                                    BMSegmentedControl(selection: $vm.redoFrames, options: [
                                        BMSelectOption(value: 12, label: "12"),
                                        BMSelectOption(value: 16, label: "16"),
                                        BMSelectOption(value: 32, label: "32"),
                                    ])
                                    .frame(width: 150)
                                }
                            }
                        }
                    }

                    // Section 3: Per-Stage LM Sampling (Collapsible)
                    DisclosureGroup(isExpanded: $showSamplingControls) {
                        VStack(spacing: 10) {
                            HStack {
                                BMSegmentedControl(selection: $activeSamplingStage, options: [
                                    BMSelectOption(value: 0, label: "Plan"),
                                    BMSelectOption(value: 1, label: "ABC"),
                                    BMSelectOption(value: 2, label: "Music"),
                                ])
                                Button("Reset") { vm.resetSamplingDefaults() }
                                    .font(.system(size: 10, weight: .semibold))
                                    .buttonStyle(BMInteractiveButtonStyle())
                                    .foregroundColor(BMTheme.accent)
                            }

                            stageSamplingEditor(
                                binding: activeSamplingStage == 0 ? $vm.planSampling :
                                         (activeSamplingStage == 1 ? $vm.abcSampling : $vm.musicSampling)
                            )
                        }
                        .padding(.top, 8)
                    } label: {
                        HStack {
                            Image(systemName: "tuningfork")
                                .foregroundColor(BMTheme.purple)
                            Text("Per-Stage LM Sampling (Plan / ABC / Music)")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(BMTheme.textPrimary)
                        }
                    }
                    .padding(11)
                    .background(BMTheme.card)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
                    .cornerRadius(10)
                }
                .padding(14)
            }

            // Sticky Generate Footer
            VStack(spacing: 8) {
                if !vm.errorMessage.isEmpty {
                    Text(vm.errorMessage)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(BMTheme.red)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                if vm.isGenerating || !vm.progressSummary.isEmpty {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            if vm.isGenerating {
                                ProgressView().controlSize(.mini)
                            }
                            Text(vm.progressSummary)
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                .foregroundColor(BMTheme.textPrimary)
                                .lineLimit(1)
                            Spacer()
                        }
                        if vm.isGenerating && vm.currentStage == "dit" && vm.ditTotalSteps > 0 {
                            ProgressView(value: Double(vm.ditStep), total: Double(vm.ditTotalSteps))
                                .tint(Color(red: 1.0, green: 0.48, blue: 0.22))
                        }
                    }
                    .padding(8)
                    .background(Color.white.opacity(0.04))
                    .cornerRadius(8)
                }

                HStack(spacing: 8) {
                    if vm.isGenerating {
                        Button(action: { vm.cancelGeneration() }) {
                            HStack(spacing: 6) {
                                Image(systemName: "stop.fill")
                                Text("Cancel Generation")
                            }
                            .font(.system(size: 13, weight: .bold))
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 11)
                            .background(BMTheme.red.opacity(0.88))
                            .cornerRadius(10)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                    } else {
                        Button(action: { vm.generate() }) {
                            HStack(spacing: 8) {
                                Image(systemName: "waveform.badge.plus")
                                    .font(.system(size: 14, weight: .bold))
                                Text("Generate Track")
                                    .font(.system(size: 13.5, weight: .bold))
                            }
                            .foregroundColor(.black)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 11)
                            .background(
                                LinearGradient(
                                    colors: [Color(red: 1.0, green: 0.58, blue: 0.24), Color(red: 1.0, green: 0.36, blue: 0.42)],
                                    startPoint: .leading, endPoint: .trailing
                                )
                            )
                            .cornerRadius(10)
                            .opacity(vm.isOnline && vm.health?.status == "ready" ? 1.0 : 0.45)
                        }
                        .buttonStyle(BMInteractiveButtonStyle())
                    }
                }
            }
            .padding(14)
            .background(Color(red: 0.065, green: 0.07, blue: 0.088))
        }
    }

    // MARK: Right Column — Track Library, Song Analysis, ABC Score

    private var inspectorColumn: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                ForEach(RightInspectorTab.allCases, id: \.self) { t in
                    Button(action: { rightTab = t }) {
                        Text(t.rawValue)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(rightTab == t ? BMTheme.textPrimary : BMTheme.textMuted)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6)
                            .background(rightTab == t ? Color.white.opacity(0.10) : Color.clear)
                            .cornerRadius(6)
                    }
                    .buttonStyle(BMInteractiveButtonStyle())
                }
            }
            .padding(8)
            .background(Color.white.opacity(0.03))

            Divider().background(BMTheme.border)

            switch rightTab {
            case .library:
                libraryListView
            case .analysis:
                analysisView
            case .abc:
                abcScoreView
            }
        }
    }

    private var libraryListView: some View {
        ScrollView {
            VStack(spacing: 8) {
                HStack {
                    Text("\(vm.tracks.count) TRACKS")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                    Spacer()
                    Button(action: { Task { await vm.refreshLibrary() } }) {
                        Label("Refresh", systemImage: "arrow.clockwise")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(BMTheme.accent)
                    }
                    .buttonStyle(BMInteractiveButtonStyle())
                }
                if vm.tracks.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "music.note.house")
                            .font(.system(size: 28))
                            .foregroundColor(BMTheme.textMuted.opacity(0.5))
                        Text("No Tracks Yet")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(BMTheme.textPrimary)
                        Text("Pick an Airah blueprint like Naam Hai Aaira and click Generate Track. Saved 24-bit masters appear here.")
                            .font(.system(size: 11))
                            .foregroundColor(BMTheme.textMuted)
                            .multilineTextAlignment(.center)
                    }
                    .padding(32)
                } else {
                    ForEach(vm.tracks) { track in
                        trackCard(track)
                    }
                }
            }
            .padding(12)
        }
    }

    private func trackCard(_ track: MusicTrack) -> some View {
        let isActive = (vm.audio.activeTrackID == track.id)
        let isSelected = (vm.selectedTrack?.id == track.id)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Button(action: {
                    vm.selectedTrack = track
                    vm.activePlanMeta = track.metadata
                    vm.activeABC = track.abc ?? ""
                    if isActive {
                        vm.audio.togglePlayPause()
                    } else if let wp = track.wav_path {
                        vm.audio.loadFile(path: wp, trackID: track.id, title: track.title, autoplay: true)
                    }
                }) {
                    Image(systemName: (isActive && vm.audio.isPlaying) ? "pause.circle.fill" : "play.circle.fill")
                        .font(.system(size: 24))
                        .foregroundColor(isActive ? Color(red: 1.0, green: 0.52, blue: 0.24) : BMTheme.accent)
                }
                .buttonStyle(BMInteractiveButtonStyle())

                VStack(alignment: .leading, spacing: 2) {
                    Text(track.title)
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(BMTheme.textPrimary)
                        .lineLimit(1)
                    HStack(spacing: 6) {
                        Text(String(format: "%.1fs", track.duration_sec))
                        if let bpm = track.metadata?.bpm, !bpm.isEmpty { Text("\(bpm) BPM") }
                        if let key = track.metadata?.keyscale, !key.isEmpty { Text(key) }
                        if let rtf = track.rtf, rtf > 0 { Text(String(format: "%.2fx RTF", rtf)) }
                    }
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(BMTheme.textMuted)
                }
                Spacer()
            }

            HStack(spacing: 6) {
                miniAction("Load", icon: "arrow.uturn.left") { vm.loadTrackSettingsIntoComposer(track) }
                miniAction("WAV", icon: "arrow.down.circle") { vm.exportTrack(track, format: "wav") }
                miniAction("MP3", icon: "arrow.down.circle") { vm.exportTrack(track, format: "mp3") }
                miniAction("FLAC", icon: "arrow.down.circle") { vm.exportTrack(track, format: "flac") }
                Spacer()
                Button(action: { vm.revealInFinder(track) }) {
                    Image(systemName: "folder").font(.system(size: 10.5)).foregroundColor(BMTheme.textMuted)
                }.buttonStyle(BMInteractiveButtonStyle()).help("Reveal in Finder")
                Button(action: { vm.deleteTrack(track) }) {
                    Image(systemName: "trash").font(.system(size: 10.5)).foregroundColor(BMTheme.red.opacity(0.75))
                }.buttonStyle(BMInteractiveButtonStyle()).help("Delete track")
            }
        }
        .padding(10)
        .background(isSelected ? Color.white.opacity(0.07) : BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(isActive ? Color(red: 1.0, green: 0.52, blue: 0.24).opacity(0.6) : BMTheme.border, lineWidth: 1))
        .cornerRadius(9)
        .contentShape(Rectangle())
        .onTapGesture {
            vm.selectedTrack = track
            vm.activePlanMeta = track.metadata
            vm.activeABC = track.abc ?? ""
        }
    }

    private var analysisView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let meta = vm.activePlanMeta {
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                        metaChip("BPM", meta.bpm ?? "—")
                        metaChip("KEY / SCALE", meta.keyscale ?? "—")
                        metaChip("TIME SIG", meta.timesignature ?? "—")
                        metaChip("LANGUAGE", meta.language ?? "—")
                        metaChip("DURATION", meta.duration.map { "\($0)s" } ?? "—")
                        if let t = vm.selectedTrack, let s = t.seed {
                            metaChip("SEED", "\(s)")
                        }
                    }

                    if let t = vm.selectedTrack, let tot = t.total_ms, tot > 0 {
                        studioCard("METAL TELEMETRY", icon: "speedometer") {
                            VStack(spacing: 5) {
                                telemetryRow("LM (Looped Qwen3.5 Q8)", String(format: "%.2fs", (t.lm_ms ?? 0) / 1000.0))
                                telemetryRow("DiT (24L Bidir + Refiner)", String(format: "%.2fs", (t.dit_ms ?? 0) / 1000.0))
                                telemetryRow("Audio Decoder + vDSP iSTFT", String(format: "%.2fs", (t.dec_ms ?? 0) / 1000.0))
                                Divider().background(BMTheme.border)
                                telemetryRow("Total / Real-Time Factor",
                                             String(format: "%.2fs (%.2fx RTF)", tot / 1000.0, t.rtf ?? 0))
                            }
                        }
                    }

                    if let cap = meta.caption, !cap.isEmpty {
                        studioCard("PLANNED CAPTION (YAML)", icon: "text.alignleft") {
                            Text(cap)
                                .font(.system(size: 11))
                                .foregroundColor(BMTheme.textPrimary)
                                .textSelection(.enabled)
                        }
                    }

                    if let raw = meta.raw_plan, !raw.isEmpty {
                        studioCard("RAW PLAN BLOCK", icon: "chevron.left.forwardslash.chevron.right") {
                            Text(raw)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(BMTheme.textMuted)
                                .textSelection(.enabled)
                        }
                    }
                } else {
                    Text("Song analysis metadata appears live after Stage 1 (Plan) finishes.")
                        .font(.system(size: 11.5))
                        .foregroundColor(BMTheme.textMuted)
                        .padding(24)
                }
            }
            .padding(12)
        }
    }

    private var abcScoreView: some View {
        VStack(alignment: .leading, spacing: 8) {
            if vm.activeABC.isEmpty {
                Text("Enable 'Generate ABC' (or paste a custom cover score) to inspect ABC musical notation here.")
                    .font(.system(size: 11.5))
                    .foregroundColor(BMTheme.textMuted)
                    .padding(24)
                Spacer()
            } else {
                HStack {
                    Text("ABC NOTATION")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                    Spacer()
                    Button("Copy ABC") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(vm.activeABC, forType: .string)
                    }
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(BMTheme.accent)
                    .buttonStyle(BMInteractiveButtonStyle())
                }
                .padding(.horizontal, 12)
                .padding(.top, 10)
                ScrollView {
                    Text(vm.activeABC)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(BMTheme.textPrimary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                }
            }
        }
    }

    // MARK: Helper Components

    private func stageSamplingEditor(binding: Binding<MusicStageSampling>) -> some View {
        VStack(spacing: 7) {
            samplingSlider("Temperature", value: binding.temperature, range: 0.0...2.0, step: 0.05, fmt: "%.2f")
            samplingIntSlider("Top-K", value: binding.top_k, range: 0...200, step: 5)
            samplingSlider("Top-P", value: binding.top_p, range: 0.1...1.0, step: 0.01, fmt: "%.2f")
            samplingSlider("Rep. Penalty", value: binding.repetition_penalty, range: 1.0...1.6, step: 0.01, fmt: "%.3f")
            samplingIntSlider("Penalty Window", value: binding.repetition_window, range: 0...256, step: 10)
        }
    }

    private func samplingSlider(_ label: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, fmt: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label).font(.system(size: 10.5)).foregroundColor(BMTheme.textMuted)
                Spacer()
                Text(String(format: fmt, value.wrappedValue))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(BMTheme.textPrimary)
            }
            Slider(value: value, in: range, step: step).controlSize(.mini)
        }
    }

    private func samplingIntSlider(_ label: String, value: Binding<Int>, range: ClosedRange<Int>, step: Int) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label).font(.system(size: 10.5)).foregroundColor(BMTheme.textMuted)
                Spacer()
                Text("\(value.wrappedValue)")
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(BMTheme.textPrimary)
            }
            Slider(value: Binding(get: { Double(value.wrappedValue) }, set: { value.wrappedValue = Int($0) }),
                   in: Double(range.lowerBound)...Double(range.upperBound), step: Double(step))
            .controlSize(.mini)
        }
    }

    private func studioCard<Content: View>(_ title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(BMTheme.accent)
                Text(title)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(BMTheme.textMuted)
            }
            content()
        }
        .padding(11)
        .background(BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(10)
    }

    private func metaChip(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(k).font(.system(size: 8.5, weight: .bold, design: .monospaced)).foregroundColor(BMTheme.textMuted)
            Text(v.isEmpty ? "—" : v).font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundColor(BMTheme.textPrimary).lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(8)
    }

    private func telemetryRow(_ k: String, _ v: String) -> some View {
        HStack {
            Text(k).font(.system(size: 10.5)).foregroundColor(BMTheme.textMuted)
            Spacer()
            Text(v).font(.system(size: 10.5, weight: .semibold, design: .monospaced)).foregroundColor(BMTheme.textPrimary)
        }
    }

    private func miniAction(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 3) {
                Image(systemName: icon).font(.system(size: 9))
                Text(title).font(.system(size: 9.5, weight: .semibold))
            }
            .foregroundColor(BMTheme.textPrimary)
            .padding(.horizontal, 6.5)
            .padding(.vertical, 3)
            .background(Color.white.opacity(0.07))
            .cornerRadius(5)
        }
        .buttonStyle(BMInteractiveButtonStyle())
    }
}

struct SparklineView: View {
    let values: [Double]
    let color: Color

    var body: some View {
        GeometryReader { geo in
            let mx = max(values.max() ?? 1.0, 1.0)
            HStack(alignment: .bottom, spacing: 4) {
                ForEach(Array(values.enumerated()), id: \.offset) { _, val in
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(color.opacity(0.85))
                        .frame(height: max(4, CGFloat(val / mx) * geo.size.height))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
        }
    }
}

// MARK: - Bottom Transport Deck + Interactive Waveform Scrubber

struct StudioTransportDeck: View {
    @ObservedObject var vm: MusicStudioViewModel
    @ObservedObject var player: StudioAudioPlayer

    var body: some View {
        HStack(spacing: 14) {
            // Play / Pause
            Button(action: {
                if player.activeTrackID == nil, let t = vm.selectedTrack, let wp = t.wav_path {
                    player.loadFile(path: wp, trackID: t.id, title: t.title, autoplay: true)
                } else {
                    player.togglePlayPause()
                }
            }) {
                Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundColor(.black)
                    .frame(width: 36, height: 36)
                    .background(Color.white)
                    .clipShape(Circle())
            }
            .buttonStyle(BMInteractiveButtonStyle())

            // Active Track Info
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(player.activeTrackTitle.isEmpty ? (vm.selectedTrack?.title ?? "Ready to Generate") : player.activeTrackTitle)
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(BMTheme.textPrimary)
                        .lineLimit(1)
                    if player.isStreamingLive {
                        Text("LIVE STREAM")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(.black)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color(red: 1.0, green: 0.48, blue: 0.22))
                            .cornerRadius(4)
                    }
                }
                Text("\(fmtTime(player.currentTime)) / \(fmtTime(player.duration)) · 48 kHz 24-bit Stereo")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(BMTheme.textMuted)
            }
            .frame(width: 215, alignment: .leading)

            // Interactive Waveform Canvas
            GeometryReader { geo in
                let bars = player.waveform.isEmpty ? Array(repeating: Float(0.12), count: 96) : player.waveform
                let progress = player.duration > 0 ? min(1.0, max(0.0, player.currentTime / player.duration)) : 0
                ZStack(alignment: .leading) {
                    Canvas { ctx, size in
                        let n = max(1, bars.count)
                        let step = size.width / CGFloat(n)
                        let barW = max(1.5, step * 0.68)
                        let midY = size.height / 2
                        for i in 0..<n {
                            let frac = Double(i) / Double(n)
                            let h = max(3.0, CGFloat(bars[i]) * (size.height - 6))
                            let rect = CGRect(x: CGFloat(i) * step, y: midY - h / 2, width: barW, height: h)
                            let path = Path(roundedRect: rect, cornerRadius: 1.5)
                            let color: Color = frac <= progress
                                ? Color(red: 1.0, green: 0.54, blue: 0.24)
                                : Color.white.opacity(0.22)
                            ctx.fill(path, with: .color(color))
                        }
                    }
                    // Playhead line
                    if player.duration > 0 {
                        Rectangle()
                            .fill(Color.white)
                            .frame(width: 2, height: geo.size.height - 2)
                            .offset(x: geo.size.width * progress)
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { val in
                            let f = max(0, min(1, val.location.x / max(1, geo.size.width)))
                            player.seek(fraction: f)
                        }
                )
            }
            .frame(height: 40)

            // Volume
            HStack(spacing: 6) {
                Image(systemName: player.volume < 0.01 ? "speaker.slash.fill" : "speaker.wave.2.fill")
                    .font(.system(size: 11))
                    .foregroundColor(BMTheme.textMuted)
                Slider(value: $player.volume, in: 0...1)
                    .frame(width: 78)
                    .controlSize(.mini)
            }

            // Quick Export Buttons for Selected Track
            if let t = vm.selectedTrack {
                Menu {
                    Button("Export 24-bit WAV...") { vm.exportTrack(t, format: "wav") }
                    Button("Export 320 kbps MP3...") { vm.exportTrack(t, format: "mp3") }
                    Button("Export 24-bit FLAC...") { vm.exportTrack(t, format: "flac") }
                    Divider()
                    Button("Reveal Master WAV in Finder") { vm.revealInFinder(t) }
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(BMTheme.textPrimary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.white.opacity(0.08))
                        .cornerRadius(7)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .background(Color(red: 0.068, green: 0.072, blue: 0.092))
    }

    private func fmtTime(_ sec: Double) -> String {
        guard sec.isFinite && sec >= 0 else { return "0:00" }
        let s = Int(sec)
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

// MARK: - LLM Engine Desktop Dashboard Tab (All Existing Features Expanded)

struct LLMDashboardWorkspace: View {
    @ObservedObject var vm: BaremetalViewModel

    var body: some View {
        HStack(spacing: 0) {
            // Left Pane: Live Engine Card, Telemetry & Model Switcher
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Live Engine Status Card (truth source — always distinct from switcher Picker!)
                    liveEngineStatusCard

                    // Telemetry Grid
                    HStack(spacing: 10) {
                        bigMetric("DECODE", value: fmtRate(vm.health?.last_metrics?.decode_tok_s), unit: "tok/s", color: BMTheme.green)
                        bigMetric("PREFILL", value: fmtRate(vm.health?.last_metrics?.prefill_tok_s), unit: "tok/s", color: BMTheme.accent)
                        bigMetric("SPEC AL", value: vm.health?.last_metrics?.avg_tok_round.map { String(format: "%.2f", $0) } ?? "—", unit: "tok/rnd", color: BMTheme.purple)
                        bigMetric("WEIGHTS", value: vm.health?.core_gb.map { String(format: "%.1f", $0) } ?? "—", unit: "GB", color: BMTheme.amber)
                    }

                    // Sparkline Card
                    if vm.decodeHistory.count >= 2 {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("DECODE THROUGHPUT HISTORY")
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(BMTheme.textMuted)
                                Spacer()
                                Text(String(format: "Peak %.1f tok/s", vm.decodeHistory.max() ?? 0))
                                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                    .foregroundColor(BMTheme.green)
                            }
                            SparklineView(values: vm.decodeHistory, color: BMTheme.green)
                                .frame(height: 54)
                        }
                        .padding(12)
                        .background(BMTheme.card)
                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
                        .cornerRadius(10)
                    }

                    // Model Switcher & Server Settings
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("MODEL SWITCHER & SETTINGS (:\(String(vm.port)))")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(BMTheme.textMuted)
                            Spacer()
                            if vm.isOnline {
                                let pending = vm.hasPendingChanges
                                Text(pending ? "PENDING CHANGES" : "MATCHES LIVE")
                                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(pending ? BMTheme.amber : BMTheme.green)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background((pending ? BMTheme.amber : BMTheme.green).opacity(0.14))
                                    .cornerRadius(4)
                            }
                            Button(action: { vm.scanModels() }) {
                                Label("Rescan", systemImage: "arrow.clockwise")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundColor(BMTheme.accent)
                            }
                            .buttonStyle(BMInteractiveButtonStyle())
                        }

                        ModelDropdownSelector(vm: vm, compact: false)

                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Context Window").font(.system(size: 10)).foregroundColor(BMTheme.textMuted)
                                BMSegmentedControl(selection: $vm.maxCtx, options: [
                                    BMSelectOption(value: 16384, label: "16K"),
                                    BMSelectOption(value: 32768, label: "32K"),
                                    BMSelectOption(value: 65536, label: "64K"),
                                    BMSelectOption(value: 131072, label: "128K"),
                                ])
                            }
                            let selArch = vm.models.first(where: { $0.id == vm.selectedModelPath })?.arch ?? ""
                            if selArch == "qwen4_exp" {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("MTP Depth").font(.system(size: 10)).foregroundColor(BMTheme.textMuted)
                                    BMSegmentedControl(selection: $vm.mtpK, options: [
                                        BMSelectOption(value: 0, label: "0"),
                                        BMSelectOption(value: 2, label: "2"),
                                        BMSelectOption(value: 3, label: "3"),
                                        BMSelectOption(value: 4, label: "4"),
                                    ])
                                }
                            } else if selArch == "nemochonk" {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("MTP Depth").font(.system(size: 10)).foregroundColor(BMTheme.textMuted)
                                    BMSegmentedControl(selection: $vm.mtpK, options: [
                                        BMSelectOption(value: 0, label: "0"),
                                        BMSelectOption(value: 1, label: "1"),
                                        BMSelectOption(value: 2, label: "2"),
                                        BMSelectOption(value: 3, label: "3"),
                                    ])
                                }
                            } else if selArch == "muse_glimmer" {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("DFlash 2 Block").font(.system(size: 10)).foregroundColor(BMTheme.textMuted)
                                    BMSegmentedControl(selection: $vm.dflashBlock, options: [
                                        BMSelectOption(value: 0, label: "Off"),
                                        BMSelectOption(value: 8, label: "B=8"),
                                        BMSelectOption(value: 16, label: "B=16"),
                                    ])
                                }
                            } else if selArch == "minicpmo" {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("Omni Modalities").font(.system(size: 10)).foregroundColor(BMTheme.textMuted)
                                    Text("Text · Vision · Audio · TTS 24kHz")
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .foregroundColor(BMTheme.accent)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(BMTheme.accent.opacity(0.14))
                                        .cornerRadius(6)
                                }
                            } else if selArch == "qwen4_moe" {
                                VStack(alignment: .leading, spacing: 4) {
                                    Toggle("PLE RAM", isOn: $vm.pleRam).controlSize(.small)
                                    Toggle("KV Int8", isOn: $vm.kvInt8).controlSize(.small)
                                }
                            }
                        }

                        Toggle(isOn: Binding(get: { vm.autoRestart }, set: { vm.setAutoRestart($0) })) {
                            Text("Auto-Restart on Crash / Reboot (60s LaunchAgent Watchdog)")
                                .font(.system(size: 11))
                                .foregroundColor(BMTheme.textPrimary)
                        }
                        .toggleStyle(.switch)
                        .controlSize(.small)

                        HStack(spacing: 8) {
                            Button(action: { vm.startOrSwitchServer() }) {
                                HStack(spacing: 6) {
                                    if vm.isTransitioning {
                                        ProgressView().controlSize(.mini)
                                    } else {
                                        Image(systemName: "play.fill")
                                    }
                                    Text(vm.isTransitioning ? vm.transitionLabel : (vm.isOnline ? "Apply / Switch Model" : "Start LLM Server"))
                                }
                                .font(.system(size: 11.5, weight: .bold))
                                .foregroundColor(.black)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .background(BMTheme.accent.opacity(vm.isTransitioning ? 0.6 : 1.0))
                                .cornerRadius(8)
                            }
                            .buttonStyle(BMInteractiveButtonStyle())
                            .disabled(vm.isTransitioning)

                            if vm.isOnline {
                                Button(action: { vm.unloadModel() }) {
                                    Label("Unload Model", systemImage: "eject.fill")
                                        .font(.system(size: 11.5, weight: .bold))
                                        .foregroundColor(BMTheme.red)
                                        .padding(.horizontal, 14)
                                        .padding(.vertical, 8)
                                        .background(BMTheme.red.opacity(0.14))
                                        .cornerRadius(8)
                                }
                                .buttonStyle(BMInteractiveButtonStyle())
                                .disabled(vm.isTransitioning)
                                .help("Unload loaded model & free GPU/RAM (keeps Baremetal Studio running)")
                            }
                        }

                        HStack(spacing: 8) {
                            utilBtn(vm.copiedURL ? "Copied /v1" : "Copy /v1 Endpoint", icon: "doc.on.doc") { vm.copyEndpoint() }
                            utilBtn("Open Showcase", icon: "chart.bar.xaxis") { vm.openShowcase() }
                            utilBtn("View Server Logs", icon: "doc.text") { vm.openLogs() }
                        }

                        if !vm.statusNote.isEmpty {
                            Text(vm.statusNote)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(BMTheme.textMuted)
                        }
                    }
                    .padding(14)
                    .background(BMTheme.card)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
                    .cornerRadius(10)
                }
                .padding(18)
            }
            .frame(width: 520)

            Divider().background(BMTheme.border)

            // Right Pane: Interactive LLM Playground
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Label("LIVE CHAT PLAYGROUND (http://127.0.0.1:\(String(vm.port))/v1)", systemImage: "terminal")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(BMTheme.textMuted)
                    Spacer()
                    if let h = vm.health {
                        Text("\(h.model ?? "") · \(h.arch_label ?? h.arch ?? "") · \(h.spec_mode ?? "")")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundColor(BMTheme.accent)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    } else {
                        Text("OFFLINE")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundColor(BMTheme.textMuted)
                    }
                }

                ScrollView {
                    Text(vm.quickReply.isEmpty ? "Send a prompt below to benchmark live Metal inference directly from baremetal Studio." : vm.quickReply)
                        .font(.system(size: 12.5, design: .monospaced))
                        .foregroundColor(vm.quickReply.isEmpty ? BMTheme.textMuted : BMTheme.textPrimary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(14)
                }
                .background(BMTheme.card)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
                .cornerRadius(10)

                HStack(spacing: 8) {
                    TextField("Ask Qwen4 / Flash-Next / NemoChonk / Muse-Glimmer / MiniCPM-o anything...", text: $vm.quickPrompt)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        .background(BMTheme.card)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(BMTheme.border, lineWidth: 1))
                        .cornerRadius(8)
                        .onSubmit { vm.sendQuickPrompt() }

                    Button(action: { vm.sendQuickPrompt() }) {
                        if vm.quickBusy {
                            ProgressView().controlSize(.small).frame(width: 72, height: 34)
                        } else {
                            Label("Send", systemImage: "paperplane.fill")
                                .font(.system(size: 12, weight: .bold))
                                .foregroundColor(.black)
                                .frame(width: 78, height: 34)
                                .background(vm.isReady ? BMTheme.accent : BMTheme.textMuted.opacity(0.4))
                                .cornerRadius(8)
                        }
                    }
                    .buttonStyle(BMInteractiveButtonStyle())
                    .disabled(!vm.isReady || vm.quickBusy)
                }
            }
            .padding(18)
        }
    }

    private var liveEngineStatusCard: some View {
        let badge: String = {
            if vm.isTransitioning {
                return (vm.transitionLabel.hasPrefix("Stopping") || vm.transitionLabel.hasPrefix("Unloading")) ? "UNLOADING" : "SWITCHING"
            }
            guard vm.isOnline, let h = vm.health else { return "OFFLINE" }
            if h.busy == true { return "BUSY" }
            return h.status.uppercased()
        }()
        let badgeColor: Color = {
            if vm.isTransitioning { return BMTheme.amber }
            guard vm.isOnline, let h = vm.health else { return BMTheme.textMuted }
            if h.busy == true { return BMTheme.cyan }
            switch h.status {
            case "ready": return BMTheme.green
            case "loading", "warming": return BMTheme.amber
            default: return BMTheme.red
            }
        }()
        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
                Text("LIVE ENGINE STATE")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(BMTheme.textMuted)
                Spacer()
                if vm.isOnline {
                    Button(action: { vm.unloadModel() }) {
                        Label("Unload Model", systemImage: "eject.fill")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(BMTheme.red)
                            .padding(.horizontal, 7.5)
                            .padding(.vertical, 3)
                            .background(BMTheme.red.opacity(0.14))
                            .cornerRadius(5)
                    }
                    .buttonStyle(BMInteractiveButtonStyle())
                    .disabled(vm.isTransitioning)
                    .help("Unload loaded model & free GPU/RAM (keeps Baremetal Studio running)")
                }
                Button(action: { Task { await vm.refreshNow() } }) {
                    Label("Refresh", systemImage: "arrow.clockwise")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(BMTheme.accent)
                }
                .buttonStyle(BMInteractiveButtonStyle())
                HStack(spacing: 5) {
                    if vm.isTransitioning || vm.health?.busy == true || vm.health?.status == "loading" || vm.health?.status == "warming" {
                        ProgressView().controlSize(.mini).scaleEffect(0.65).frame(width: 9, height: 9)
                    } else {
                        Circle().fill(badgeColor).frame(width: 7, height: 7)
                    }
                    Text(badge)
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(badgeColor)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(badgeColor.opacity(0.14))
                .cornerRadius(99)
            }

            Text(vm.health?.model ?? (vm.isTransitioning ? vm.transitionLabel : "No Model Loaded"))
                .font(.system(size: 14, weight: .bold, design: .monospaced))
                .foregroundColor(BMTheme.textPrimary)
                .lineLimit(1)
                .truncationMode(.middle)

            if let h = vm.health {
                if (h.status == "loading" || h.status == "warming" || h.status == "error"),
                   let st = h.stage, !st.isEmpty {
                    Text(st)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(h.status == "error" ? BMTheme.red : BMTheme.amber)
                        .lineLimit(2)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        statusPill("PORT :\(vm.port)", BMTheme.textMuted)
                        if let arch = h.arch_label ?? h.arch { statusPill(arch, BMTheme.cyan) }
                        if let cg = h.core_gb, cg > 0 { statusPill(String(format: "CORE %.1fG", cg), BMTheme.textMuted) }
                        if let cx = h.max_ctx, cx > 0 { statusPill("CTX \(cx / 1024)K", BMTheme.textMuted) }
                        if let sp = h.spec_mode, !sp.isEmpty { statusPill("SPEC \(sp.uppercased())", BMTheme.accent) }
                        if h.residency_active == true {
                            statusPill(String(format: "RESIDENT %.1fG", h.residency_gb ?? h.core_gb ?? 0), BMTheme.green)
                        } else if h.status == "ready" {
                            statusPill("IDLE (RAM FREE)", BMTheme.textMuted)
                        }
                        if let lm = h.load_ms, lm > 0 { statusPill(String(format: "LOAD %.1fs", lm / 1000.0), BMTheme.textMuted) }
                    }
                }
            } else if vm.isTransitioning {
                Text(vm.transitionLabel)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(BMTheme.amber)
            } else {
                Text(vm.statusNote.isEmpty ? "No baremetal LLM server responding. Select a model below and click Start LLM Server." : vm.statusNote)
                    .font(.system(size: 10.5))
                    .foregroundColor(BMTheme.textMuted)
            }
        }
        .padding(13)
        .background(BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(badgeColor.opacity(vm.isOnline || vm.isTransitioning ? 0.35 : 0.0), lineWidth: 1))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(10)
    }

    private func statusPill(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
            .foregroundColor(color)
            .padding(.horizontal, 6.5)
            .padding(.vertical, 3)
            .background(color.opacity(0.14))
            .cornerRadius(4)
    }

    private func fmtRate(_ v: Double?) -> String {
        guard let x = v, x > 0.05 else { return "—" }
        return x >= 100 ? String(format: "%.0f", x) : String(format: "%.1f", x)
    }

    private func bigMetric(_ title: String, value: String, unit: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundColor(BMTheme.textMuted)
            HStack(alignment: .lastTextBaseline, spacing: 3) {
                Text(value).font(.system(size: 20, weight: .bold, design: .monospaced)).foregroundColor(color)
                Text(unit).font(.system(size: 9.5, design: .monospaced)).foregroundColor(BMTheme.textMuted)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(BMTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(BMTheme.border, lineWidth: 1))
        .cornerRadius(9)
    }

    private func utilBtn(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundColor(BMTheme.textPrimary)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.white.opacity(0.07))
                .cornerRadius(7)
        }
        .buttonStyle(BMInteractiveButtonStyle())
    }
}
