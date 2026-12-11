import Foundation

struct PendingMeeting: Identifiable {
    let oggURL: URL
    let metaURL: URL
    let title: String
    let sizeBytes: Int64
    let createdAt: Date
    var id: String { oggURL.path }
}

struct UploadOutcome {
    let title: String
    let vaultWebURL: URL?
    let summaryWebURL: URL?
    let localNoteId: Int?
    let durationSec: Double
}

struct SavedRecording {
    let oggURL: URL
    let metaURL: URL
    let title: String
}

/// Manages local recording (ow-audio-tap + ffmpeg :default), 24 kbps Opus caching in
/// ~/.cache/ow-meetings/, and HTTP-200-confirmed uploads via ~/.local/bin/ow-meeting.
final class MeetingPipeline {
    let cacheDir: URL
    private let tapBin: URL
    private let owMeetingBin: URL
    private let ffmpegBin: URL

    private let workQueue = DispatchQueue(label: "com.openwhispr.meetingbar.pipeline", qos: .userInitiated)
    private var activeDir: URL?
    private var tapProc: Process?
    private var micProc: Process?
    private var activeTitle: String = ""
    private(set) var isRecording: Bool = false
    private(set) var captureMode: String = ""
    private(set) var recordingStartedAt: Date?

    init() {
        let home = FileManager.default.homeDirectoryForCurrentUser
        self.cacheDir = home.appendingPathComponent(".cache/ow-meetings", isDirectory: true)
        self.tapBin = home.appendingPathComponent(".local/bin/ow-audio-tap")
        self.owMeetingBin = home.appendingPathComponent(".local/bin/ow-meeting")
        if FileManager.default.isExecutableFile(atPath: "/opt/homebrew/bin/ffmpeg") {
            self.ffmpegBin = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        } else {
            self.ffmpegBin = URL(fileURLWithPath: "/usr/local/bin/ffmpeg")
        }
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
    }

    private func toolEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let extra = "\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = extra + (env["PATH"].map { ":\($0)" } ?? "")
        return env
    }

    private func startSystemTap(outputWav: URL) -> Process? {
        guard FileManager.default.isExecutableFile(atPath: tapBin.path) else { return nil }
        let proc = Process()
        proc.executableURL = tapBin
        proc.arguments = [outputWav.path]
        proc.environment = toolEnvironment()
        let errPipe = Pipe()
        proc.standardError = errPipe
        proc.standardOutput = FileHandle.nullDevice
        do {
            try proc.run()
        } catch {
            return nil
        }
        let deadline = Date().addingTimeInterval(2.5)
        let fd = errPipe.fileHandleForReading.fileDescriptor
        var buf = Data()
        while Date() < deadline {
            if !proc.isRunning { return nil }
            var fds = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            if poll(&fds, 1, 100) > 0 {
                let chunk = errPipe.fileHandleForReading.availableData
                if chunk.isEmpty { break }
                buf.append(chunk)
                if let text = String(data: buf, encoding: .utf8), text.contains("READY") {
                    return proc
                }
            }
        }
        return proc.isRunning ? proc : nil
    }

    func startRecording(micOnly: Bool = false, completion: @escaping (Result<String, Error>) -> Void) {
        workQueue.async { [weak self] in
            guard let self else { return }
            guard !self.isRecording else { return }
            try? FileManager.default.createDirectory(at: self.cacheDir, withIntermediateDirectories: true)

            let now = Date()
            let fmt = DateFormatter()
            fmt.dateFormat = "yyyy-MM-dd-HHmmss"
            let stamp = fmt.string(from: now)
            let titleFmt = DateFormatter()
            titleFmt.dateFormat = "yyyy-MM-dd HH:mm"
            let title = "Meeting \(titleFmt.string(from: now))"

            let workDir = self.cacheDir.appendingPathComponent("active-\(stamp)", isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            } catch {
                DispatchQueue.main.async { completion(.failure(error)) }
                return
            }

            let sysWav = workDir.appendingPathComponent("sys.wav")
            let micWav = workDir.appendingPathComponent("mic.wav")

            let tap = micOnly ? nil : self.startSystemTap(outputWav: sysWav)

            let mic = Process()
            mic.executableURL = self.ffmpegBin
            mic.arguments = [
                "-y", "-loglevel", "error",
                "-f", "avfoundation", "-i", ":default",
                "-ar", "16000", "-ac", "1", micWav.path,
            ]
            mic.environment = self.toolEnvironment()
            let stdinPipe = Pipe()
            mic.standardInput = stdinPipe
            mic.standardOutput = FileHandle.nullDevice
            mic.standardError = FileHandle.nullDevice
            do {
                try mic.run()
            } catch {
                if let tap, tap.isRunning { tap.interrupt() }
                try? FileManager.default.removeItem(at: workDir)
                DispatchQueue.main.async { completion(.failure(error)) }
                return
            }

            self.activeDir = workDir
            self.tapProc = tap
            self.micProc = mic
            self.activeTitle = title
            self.captureMode = tap != nil ? "System + Mic" : "Mic only"
            self.recordingStartedAt = now
            self.isRecording = true

            let mode = self.captureMode
            DispatchQueue.main.async { completion(.success(mode)) }
        }
    }

    private func stopProcess(_ proc: Process?, sendQuitChar: Bool) {
        guard let proc, proc.isRunning else { return }
        if sendQuitChar, let pipe = proc.standardInput as? Pipe {
            try? pipe.fileHandleForWriting.write(contentsOf: Data("q".utf8))
            try? pipe.fileHandleForWriting.close()
        } else {
            kill(proc.processIdentifier, SIGINT)
        }
        let deadline = Date().addingTimeInterval(5.0)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if proc.isRunning {
            proc.terminate()
            Thread.sleep(forTimeInterval: 0.5)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
    }

    private func fileHasAudio(_ url: URL) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64 else { return false }
        return size > 1024
    }

    func stopRecording(completion: @escaping (Result<SavedRecording, Error>) -> Void) {
        workQueue.async { [weak self] in
            guard let self, self.isRecording, let workDir = self.activeDir else { return }
            let tap = self.tapProc
            let mic = self.micProc
            let title = self.activeTitle
            let started = self.recordingStartedAt ?? Date()

            self.tapProc = nil
            self.micProc = nil
            self.activeDir = nil
            self.isRecording = false
            self.recordingStartedAt = nil

            self.stopProcess(tap, sendQuitChar: false)
            self.stopProcess(mic, sendQuitChar: true)

            defer { try? FileManager.default.removeItem(at: workDir) }

            let sysWav = workDir.appendingPathComponent("sys.wav")
            let micWav = workDir.appendingPathComponent("mic.wav")
            let hasSys = self.fileHasAudio(sysWav)
            let hasMic = self.fileHasAudio(micWav)
            guard hasSys || hasMic else {
                let err = NSError(
                    domain: "OWMeetingBar",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "No audio captured. Check Microphone & System Audio permissions."]
                )
                DispatchQueue.main.async { completion(.failure(err)) }
                return
            }

            let fmt = DateFormatter()
            fmt.dateFormat = "yyyy-MM-dd-HHmmss"
            let stem = fmt.string(from: started)
            let outOgg = self.cacheDir.appendingPathComponent("\(stem).ogg")
            let outMeta = self.cacheDir.appendingPathComponent("\(stem).json")

            let opusArgs = ["-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", outOgg.path]
            let args: [String]
            if hasSys && hasMic {
                args = [
                    "-y", "-loglevel", "error",
                    "-i", sysWav.path, "-i", micWav.path,
                    "-filter_complex", "[0:a]aresample=16000,aformat=channel_layouts=mono[s];[1:a]aresample=16000,aformat=channel_layouts=mono[m];[s][m]amix=inputs=2:duration=longest:normalize=0[out]",
                    "-map", "[out]",
                ] + opusArgs
            } else {
                let src = hasSys ? sysWav : micWav
                args = ["-y", "-loglevel", "error", "-i", src.path, "-ar", "16000", "-ac", "1"] + opusArgs
            }

            let mix = Process()
            mix.executableURL = self.ffmpegBin
            mix.arguments = args
            mix.environment = self.toolEnvironment()
            let errPipe = Pipe()
            mix.standardError = errPipe
            mix.standardOutput = FileHandle.nullDevice
            do {
                try mix.run()
                mix.waitUntilExit()
                guard mix.terminationStatus == 0 else {
                    let msg = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "ffmpeg failed"
                    throw NSError(domain: "OWMeetingBar", code: 2, userInfo: [NSLocalizedDescriptionKey: msg.trimmingCharacters(in: .whitespacesAndNewlines)])
                }
                let meta: [String: String] = [
                    "title": title,
                    "created_at": ISO8601DateFormatter().string(from: started),
                ]
                let metaData = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted])
                try metaData.write(to: outMeta)
                let saved = SavedRecording(oggURL: outOgg, metaURL: outMeta, title: title)
                DispatchQueue.main.async { completion(.success(saved)) }
            } catch {
                DispatchQueue.main.async { completion(.failure(error)) }
            }
        }
    }

    func listPending() -> [PendingMeeting] {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: cacheDir,
            includingPropertiesForKeys: [.fileSizeKey, .creationDateKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }
        return urls
            .filter { $0.pathExtension.lowercased() == "ogg" }
            .compactMap { ogg -> PendingMeeting? in
                let meta = ogg.deletingPathExtension().appendingPathExtension("json")
                let vals = try? ogg.resourceValues(forKeys: [.fileSizeKey, .creationDateKey])
                let size = Int64(vals?.fileSize ?? 0)
                let created = vals?.creationDate ?? Date()
                var title = ogg.deletingPathExtension().lastPathComponent
                if let data = try? Data(contentsOf: meta),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let t = obj["title"] as? String, !t.isEmpty {
                    title = t
                }
                return PendingMeeting(oggURL: ogg, metaURL: meta, title: title, sizeBytes: size, createdAt: created)
            }
            .sorted { $0.createdAt > $1.createdAt }
    }

    func uploadFile(
        _ fileURL: URL,
        title: String,
        deleteOnSuccess: Bool,
        completion: @escaping (Result<UploadOutcome, Error>) -> Void
    ) {
        workQueue.async { [weak self] in
            guard let self else { return }
            let proc = Process()
            proc.executableURL = self.owMeetingBin
            var args = [
                "upload", fileURL.path,
                "--title", title,
                "--source", "ow-meeting-bar",
                "--json",
            ]
            if deleteOnSuccess {
                args.append("--delete-on-success")
            }
            proc.arguments = args
            proc.environment = self.toolEnvironment()
            let outPipe = Pipe()
            let errPipe = Pipe()
            proc.standardOutput = outPipe
            proc.standardError = errPipe
            do {
                try proc.run()
                let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                guard proc.terminationStatus == 0 else {
                    let msg = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "Upload failed"
                    throw NSError(domain: "OWMeetingBar", code: Int(proc.terminationStatus), userInfo: [NSLocalizedDescriptionKey: msg.isEmpty ? "Upload failed (exit \(proc.terminationStatus))" : msg])
                }
                guard let obj = try JSONSerialization.jsonObject(with: outData) as? [String: Any] else {
                    throw NSError(domain: "OWMeetingBar", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid JSON response from ow-meeting"])
                }
                let outcome = UploadOutcome(
                    title: (obj["title"] as? String) ?? title,
                    vaultWebURL: (obj["vault_web_url"] as? String).flatMap(URL.init(string:)),
                    summaryWebURL: (obj["summary_web_url"] as? String).flatMap(URL.init(string:)),
                    localNoteId: obj["local_note_id"] as? Int,
                    durationSec: (obj["duration"] as? Double) ?? 0.0
                )
                DispatchQueue.main.async { completion(.success(outcome)) }
            } catch {
                DispatchQueue.main.async { completion(.failure(error)) }
            }
        }
    }

    func shutdown() {
        stopProcess(tapProc, sendQuitChar: false)
        stopProcess(micProc, sendQuitChar: true)
    }
}
