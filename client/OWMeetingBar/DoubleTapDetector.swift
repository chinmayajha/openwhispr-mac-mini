import Foundation

/// Pure state machine detecting a clean double-tap of Right Option (keyCode 61 / 0x3D).
/// Cancels if any other key or modifier is pressed during either tap.
final class RightOptionDoubleTapDetector {
    static let rightOptionKeyCode: UInt16 = 61

    private let maxTapDuration: TimeInterval
    private let maxTapGap: TimeInterval
    private let cooldown: TimeInterval

    private var optionDownAt: TimeInterval?
    private var tainted: Bool = false
    private var lastCleanTapReleaseAt: TimeInterval?
    private var lastTriggerAt: TimeInterval = -100.0

    init(
        maxTapDuration: TimeInterval = 0.35,
        maxTapGap: TimeInterval = 0.42,
        cooldown: TimeInterval = 0.60
    ) {
        self.maxTapDuration = maxTapDuration
        self.maxTapGap = maxTapGap
        self.cooldown = cooldown
    }

    /// Call on every keyDown event (global or local) to cancel Option+key combos.
    func handleOtherKeyDown() {
        tainted = true
        optionDownAt = nil
        lastCleanTapReleaseAt = nil
    }

    /// Call on flagsChanged events. Returns true when a clean double-tap of Right Option completes.
    func handleFlagsChanged(
        keyCode: UInt16,
        optionPressed: Bool,
        hasOtherModifiers: Bool,
        timestamp: TimeInterval
    ) -> Bool {
        if hasOtherModifiers {
            handleOtherKeyDown()
            return false
        }
        guard keyCode == Self.rightOptionKeyCode else {
            if optionPressed {
                handleOtherKeyDown()
            }
            return false
        }
        if optionPressed {
            if optionDownAt == nil {
                optionDownAt = timestamp
                tainted = false
            }
            return false
        }
        guard let downAt = optionDownAt else { return false }
        optionDownAt = nil
        let held = timestamp - downAt
        if tainted || held < 0 || held > maxTapDuration {
            lastCleanTapReleaseAt = nil
            return false
        }
        if let prev = lastCleanTapReleaseAt,
           timestamp - prev <= maxTapGap,
           timestamp - lastTriggerAt >= cooldown {
            lastCleanTapReleaseAt = nil
            lastTriggerAt = timestamp
            return true
        }
        lastCleanTapReleaseAt = timestamp
        return false
    }
}
