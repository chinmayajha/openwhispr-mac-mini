import AVFoundation
import CoreAudio
import Foundation

// Captures macOS system audio via CoreAudio Process Tap (macOS 14.2+, zero virtual drivers)
// into a WAV file until SIGINT/SIGTERM or stdin EOF.
// Usage: ow-audio-tap <output.wav>

guard CommandLine.arguments.count == 2 else {
    fputs("Usage: ow-audio-tap <output.wav>\n", stderr)
    exit(2)
}

let outputURL = URL(fileURLWithPath: CommandLine.arguments[1])
let tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
let tapUUID = UUID()
tapDesc.uuid = tapUUID
tapDesc.name = "OpenWhispr Meeting Tap"
tapDesc.muteBehavior = .unmuted

var tapID = AudioObjectID(kAudioObjectUnknown)
var status = AudioHardwareCreateProcessTap(tapDesc, &tapID)
guard status == noErr, tapID != kAudioObjectUnknown else {
    fputs("CoreAudio tap failed (OSStatus=\(status)). Grant System Audio Recording permission or use --mic-only.\n", stderr)
    exit(1)
}

let aggUID = "com.openwhispr.meeting.agg.\(UUID().uuidString)"
let aggDesc: [String: Any] = [
    kAudioAggregateDeviceNameKey: "OpenWhispr Meeting Aggregate",
    kAudioAggregateDeviceUIDKey: aggUID,
    kAudioAggregateDeviceIsPrivateKey: true,
    kAudioAggregateDeviceIsStackedKey: false,
    kAudioAggregateDeviceTapAutoStartKey: true,
    kAudioAggregateDeviceTapListKey: [
        [
            kAudioSubTapUIDKey: tapUUID.uuidString,
            kAudioSubTapDriftCompensationKey: true,
        ]
    ],
]

var aggID = AudioObjectID(kAudioObjectUnknown)
status = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &aggID)
guard status == noErr, aggID != kAudioObjectUnknown else {
    AudioHardwareDestroyProcessTap(tapID)
    fputs("Aggregate device failed (OSStatus=\(status)).\n", stderr)
    exit(1)
}

var asbd = AudioStreamBasicDescription()
var asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
var fmtAddr = AudioObjectPropertyAddress(
    mSelector: kAudioDevicePropertyStreamFormat,
    mScope: kAudioDevicePropertyScopeInput,
    mElement: kAudioObjectPropertyElementMain
)
status = AudioObjectGetPropertyData(aggID, &fmtAddr, 0, nil, &asbdSize, &asbd)
guard status == noErr, let format = AVAudioFormat(streamDescription: &asbd) else {
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    fputs("Failed to query tap audio format (OSStatus=\(status)).\n", stderr)
    exit(1)
}

let audioFile: AVAudioFile
do {
    audioFile = try AVAudioFile(
        forWriting: outputURL,
        settings: format.settings,
        commonFormat: format.commonFormat,
        interleaved: format.isInterleaved
    )
} catch {
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    fputs("Failed to open output WAV: \(error)\n", stderr)
    exit(1)
}

let writeQueue = DispatchQueue(label: "com.openwhispr.tap.write")
var ioProcID: AudioDeviceIOProcID?
var stopped = false

status = AudioDeviceCreateIOProcIDWithBlock(&ioProcID, aggID, writeQueue) { _, inInputData, _, _, _ in
    if stopped { return }
    let raw = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
    guard let first = raw.first, first.mDataByteSize > 0 else { return }
    let bytesPerFrame = max(UInt32(1), format.streamDescription.pointee.mBytesPerFrame)
    let frameCount = first.mDataByteSize / bytesPerFrame
    guard frameCount > 0,
          let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else { return }
    pcm.frameLength = frameCount
    let dst = UnsafeMutableAudioBufferListPointer(pcm.mutableAudioBufferList)
    for i in 0..<min(raw.count, dst.count) {
        if let s = raw[i].mData, let d = dst[i].mData {
            let n = min(Int(raw[i].mDataByteSize), Int(dst[i].mDataByteSize))
            memcpy(d, s, n)
            dst[i].mDataByteSize = UInt32(n)
        }
    }
    try? audioFile.write(from: pcm)
}

guard status == noErr, let procID = ioProcID else {
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    fputs("Failed to create IOProc (OSStatus=\(status)).\n", stderr)
    exit(1)
}

status = AudioDeviceStart(aggID, procID)
guard status == noErr else {
    AudioDeviceDestroyIOProcID(aggID, procID)
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    fputs("Failed to start audio tap (OSStatus=\(status)).\n", stderr)
    exit(1)
}

func shutdown() -> Never {
    writeQueue.sync { stopped = true }
    AudioDeviceStop(aggID, procID)
    AudioDeviceDestroyIOProcID(aggID, procID)
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    exit(0)
}

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)
let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigInt.setEventHandler { shutdown() }
sigInt.resume()
let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
sigTerm.setEventHandler { shutdown() }
sigTerm.resume()

fputs("READY\n", stderr)
fflush(stderr)
dispatchMain()
