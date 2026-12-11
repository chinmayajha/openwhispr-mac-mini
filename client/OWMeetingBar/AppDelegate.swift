import AppKit
import CoreGraphics
import Foundation
import UserNotifications

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private let pipeline = MeetingPipeline()
    private let detector = RightOptionDoubleTapDetector()

    private var globalMonitor: Any?
    private var localMonitor: Any?
    private var tickTimer: Timer?
    private var flashResetTimer: Timer?

    private var isUploading = false
    private var drainingPending = false
    private var statusMessage = "Idle — Double-tap Right ⌥ to record"
    private var lastOutcome: UploadOutcome?
    private var lastError: String?

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        updateStatusBarAppearance()
        rebuildMenu()
        installHotkeyMonitors()
        requestNotificationPermission()
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let globalMonitor { NSEvent.removeMonitor(globalMonitor) }
        if let localMonitor { NSEvent.removeMonitor(localMonitor) }
        tickTimer?.invalidate()
        pipeline.shutdown()
    }

    private func requestNotificationPermission() {
        guard Bundle.main.bundleURL.pathExtension == "app" else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    private func postNotification(title: String, body: String) {
        guard Bundle.main.bundleURL.pathExtension == "app" else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(req)
    }

    private func installHotkeyMonitors() {
        let mask: NSEvent.EventTypeMask = [.flagsChanged, .keyDown]
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] event in
            self?.processKeyEvent(event)
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: mask) { [weak self] event in
            self?.processKeyEvent(event)
            return event
        }
    }

    private func processKeyEvent(_ event: NSEvent) {
        if event.type == .keyDown {
            detector.handleOtherKeyDown()
            return
        }
        guard event.type == .flagsChanged else { return }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let otherMods = !flags.intersection([.command, .control, .shift, .function]).isEmpty
        let triggered = detector.handleFlagsChanged(
            keyCode: event.keyCode,
            optionPressed: flags.contains(.option),
            hasOtherModifiers: otherMods,
            timestamp: event.timestamp
        )
        if triggered {
            DispatchQueue.main.async { [weak self] in
                self?.toggleRecording()
            }
        }
    }

    @objc private func toggleRecording() {
        if pipeline.isRecording {
            stopAndUpload()
        } else {
            startRecording(micOnly: false)
        }
    }

    @objc private func startMicOnlyRecording() {
        guard !pipeline.isRecording else { return }
        startRecording(micOnly: true)
    }

    private func startRecording(micOnly: Bool) {
        flashResetTimer?.invalidate()
        lastError = nil
        statusMessage = "Starting recording…"
        updateStatusBarAppearance()
        rebuildMenu()

        pipeline.startRecording(micOnly: micOnly) { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let mode):
                NSSound(named: NSSound.Name("Tink"))?.play()
                self.statusMessage = "Recording (\(mode))"
                self.startTickTimer()
                self.updateStatusBarAppearance()
                self.rebuildMenu()
            case .failure(let err):
                self.lastError = err.localizedDescription
                self.statusMessage = "Failed to start recording"
                self.updateStatusBarAppearance()
                self.rebuildMenu()
                self.postNotification(title: "OWMeetingBar Error", body: err.localizedDescription)
            }
        }
    }

    private func stopAndUpload() {
        tickTimer?.invalidate()
        tickTimer = nil
        NSSound(named: NSSound.Name("Pop"))?.play()
        statusMessage = "Mixing 24 kbps Opus…"
        isUploading = true
        updateStatusBarAppearance()
        rebuildMenu()

        pipeline.stopRecording { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let saved):
                self.uploadRecording(saved.oggURL, title: saved.title, deleteOnSuccess: true)
            case .failure(let err):
                self.isUploading = false
                self.lastError = err.localizedDescription
                self.statusMessage = "Recording failed"
                self.updateStatusBarAppearance()
                self.rebuildMenu()
                self.postNotification(title: "Recording Failed", body: err.localizedDescription)
            }
        }
    }

    private func uploadRecording(_ fileURL: URL, title: String, deleteOnSuccess: Bool) {
        isUploading = true
        lastError = nil
        statusMessage = "Transcribing on Mac mini…"
        updateStatusBarAppearance()
        rebuildMenu()

        pipeline.uploadFile(fileURL, title: title, deleteOnSuccess: deleteOnSuccess) { [weak self] result in
            guard let self else { return }
            self.isUploading = false
            switch result {
            case .success(let outcome):
                self.lastOutcome = outcome
                self.statusMessage = "Saved: \(outcome.title)"
                self.postNotification(
                    title: "Meeting Transcribed",
                    body: "\(outcome.title) (\(Int(outcome.durationSec))s) saved to OpenWhispr Notes & GitHub."
                )
                self.flashStatusTitle("✓ Saved")
                if self.drainingPending, let next = self.pipeline.listPending().first {
                    self.uploadRecording(next.oggURL, title: next.title, deleteOnSuccess: true)
                    return
                }
                self.drainingPending = false
            case .failure(let err):
                self.drainingPending = false
                self.lastError = err.localizedDescription
                self.statusMessage = "Upload failed (cached safely for retry)"
                self.postNotification(
                    title: "Upload Retained Locally",
                    body: "Saved in ~/.cache/ow-meetings/ — retry from menu bar. \(err.localizedDescription)"
                )
            }
            self.updateStatusBarAppearance()
            self.rebuildMenu()
        }
    }

    private func flashStatusTitle(_ label: String) {
        flashResetTimer?.invalidate()
        statusItem.button?.title = " \(label)"
        flashResetTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: false) { [weak self] _ in
            self?.updateStatusBarAppearance()
        }
    }

    private func startTickTimer() {
        tickTimer?.invalidate()
        tickTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            self?.updateStatusBarAppearance()
        }
    }

    private func formatElapsed(_ seconds: TimeInterval) -> String {
        let total = max(0, Int(seconds))
        let hrs = total / 3600
        let mins = (total % 3600) / 60
        let secs = total % 60
        return hrs > 0
            ? String(format: "%d:%02d:%02d", hrs, mins, secs)
            : String(format: "%02d:%02d", mins, secs)
    }

    private func updateStatusBarAppearance() {
        guard let button = statusItem.button else { return }
        if pipeline.isRecording {
            let elapsed = Date().timeIntervalSince(pipeline.recordingStartedAt ?? Date())
            button.image = NSImage(systemSymbolName: "record.circle.fill", accessibilityDescription: "Recording")
            button.contentTintColor = .systemRed
            button.title = " \(formatElapsed(elapsed))"
        } else if isUploading {
            button.image = NSImage(systemSymbolName: "arrow.up.circle", accessibilityDescription: "Uploading")
            button.contentTintColor = .controlAccentColor
            button.title = " Sync…"
        } else {
            let pendingCount = pipeline.listPending().count
            button.image = NSImage(systemSymbolName: "waveform.circle", accessibilityDescription: "OWMeetingBar")
            button.contentTintColor = pendingCount > 0 ? .systemOrange : nil
            button.title = pendingCount > 0 ? " \(pendingCount)" : ""
        }
    }

    @objc private func uploadExistingFile() {
        let panel = NSOpenPanel()
        panel.title = "Upload Audio/Video to Mac Mini"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            let title = url.deletingPathExtension().lastPathComponent
                .replacingOccurrences(of: "_", with: " ")
                .replacingOccurrences(of: "-", with: " ")
            uploadRecording(url, title: title.isEmpty ? "Meeting" : title, deleteOnSuccess: false)
        }
    }

    @objc private func retryAllPending() {
        guard !isUploading else { return }
        let items = pipeline.listPending()
        guard let first = items.first else { return }
        drainingPending = true
        uploadRecording(first.oggURL, title: first.title, deleteOnSuccess: true)
    }

    @objc private func retrySinglePending(_ sender: NSMenuItem) {
        guard !isUploading, let oggURL = sender.representedObject as? URL else { return }
        let title = pipeline.listPending().first(where: { $0.oggURL == oggURL })?.title
            ?? oggURL.deletingPathExtension().lastPathComponent
        drainingPending = false
        uploadRecording(oggURL, title: title, deleteOnSuccess: true)
    }

    @objc private func openLastVaultURL() {
        if let url = lastOutcome?.summaryWebURL ?? lastOutcome?.vaultWebURL {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func openCacheFolder() {
        NSWorkspace.shared.open(pipeline.cacheDir)
    }

    @objc private func openInputMonitoringSettings() {
        CGRequestListenEventAccess()
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }

    private func rebuildMenu() {
        let menu = NSMenu()

        let header = NSMenuItem(title: statusMessage, action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)

        if let lastError {
            let errItem = NSMenuItem(title: "Error: \(String(lastError.prefix(72)))", action: nil, keyEquivalent: "")
            errItem.isEnabled = false
            menu.addItem(errItem)
        }

        menu.addItem(.separator())

        if pipeline.isRecording {
            let stop = NSMenuItem(title: "Stop & Transcribe on Mac Mini (⌥⌥)", action: #selector(toggleRecording), keyEquivalent: "")
            stop.target = self
            menu.addItem(stop)
        } else {
            let start = NSMenuItem(title: "Start Meeting Recording (⌥⌥)", action: #selector(toggleRecording), keyEquivalent: "")
            start.target = self
            start.isEnabled = !isUploading
            menu.addItem(start)

            let micOnly = NSMenuItem(title: "Start Recording (Mic Only)", action: #selector(startMicOnlyRecording), keyEquivalent: "")
            micOnly.target = self
            micOnly.isEnabled = !isUploading
            menu.addItem(micOnly)
        }

        let upload = NSMenuItem(title: "Upload Audio/Video File…", action: #selector(uploadExistingFile), keyEquivalent: "")
        upload.target = self
        upload.isEnabled = !pipeline.isRecording && !isUploading
        menu.addItem(upload)

        let pending = pipeline.listPending()
        if !pending.isEmpty {
            menu.addItem(.separator())
            let retryAll = NSMenuItem(title: "Retry Pending Upload (\(pending.count) cached)", action: #selector(retryAllPending), keyEquivalent: "")
            retryAll.target = self
            retryAll.isEnabled = !isUploading
            menu.addItem(retryAll)

            for item in pending.prefix(5) {
                let mb = String(format: "%.1f MB", Double(item.sizeBytes) / 1_000_000.0)
                let single = NSMenuItem(title: "Retry: \(item.title) (\(mb))", action: #selector(retrySinglePending(_:)), keyEquivalent: "")
                single.target = self
                single.representedObject = item.oggURL
                single.isEnabled = !isUploading
                menu.addItem(single)
            }
        }

        if let lastOutcome {
            menu.addItem(.separator())
            let lastItem = NSMenuItem(title: "Open Last in GitHub: \(lastOutcome.title)", action: #selector(openLastVaultURL), keyEquivalent: "")
            lastItem.target = self
            menu.addItem(lastItem)
        }

        menu.addItem(.separator())

        if !CGPreflightListenEventAccess() {
            let perm = NSMenuItem(title: "Enable Right ⌥⌥ Hotkey (Input Monitoring)…", action: #selector(openInputMonitoringSettings), keyEquivalent: "")
            perm.target = self
            menu.addItem(perm)
        }

        let openCache = NSMenuItem(title: "Open Local Cache (~/.cache/ow-meetings)", action: #selector(openCacheFolder), keyEquivalent: "")
        openCache.target = self
        menu.addItem(openCache)

        let quit = NSMenuItem(title: "Quit OWMeetingBar", action: #selector(quitApp), keyEquivalent: "q")
        quit.target = self
        menu.addItem(quit)

        statusItem.menu = menu
    }
}
