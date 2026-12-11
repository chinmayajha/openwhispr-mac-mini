import Foundation

func expect(_ condition: Bool, _ msg: String) {
    if !condition {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

@main
struct DoubleTapTestRunner {
    static func main() {
        // 1. Clean double-tap of Right Option triggers exactly once
        do {
            let d = RightOptionDoubleTapDetector()
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 1.00), "tap 1 down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 1.10), "tap 1 up")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 1.25), "tap 2 down")
            expect(d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 1.35), "tap 2 up should trigger")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 1.45), "tap 3 down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 1.52), "tap 3 cooldown")
        }

        // 2. Left Option (keyCode 58) is ignored
        do {
            let d = RightOptionDoubleTapDetector()
            expect(!d.handleFlagsChanged(keyCode: 58, optionPressed: true, hasOtherModifiers: false, timestamp: 1.00), "left 1 down")
            expect(!d.handleFlagsChanged(keyCode: 58, optionPressed: false, hasOtherModifiers: false, timestamp: 1.08), "left 1 up")
            expect(!d.handleFlagsChanged(keyCode: 58, optionPressed: true, hasOtherModifiers: false, timestamp: 1.18), "left 2 down")
            expect(!d.handleFlagsChanged(keyCode: 58, optionPressed: false, hasOtherModifiers: false, timestamp: 1.26), "left 2 up ignored")
        }

        // 3. Option + key combo cancels detection
        do {
            let d = RightOptionDoubleTapDetector()
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 2.00), "combo down")
            d.handleOtherKeyDown()
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 2.08), "combo up ignored")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 2.15), "next tap down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 2.22), "single tap after combo")
        }

        // 4. Slow gap (> 0.42s) or long hold (> 0.35s) does NOT trigger
        do {
            let d = RightOptionDoubleTapDetector()
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 3.00), "slow 1 down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 3.08), "slow 1 up")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 3.60), "slow 2 down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 3.68), "slow 2 gap ignored")

            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 5.00), "long hold down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 5.50), "long hold up")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 5.60), "after hold down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 5.68), "after hold ignored")
        }

        // 5. Other modifiers (Cmd+Option) cancel detection
        do {
            let d = RightOptionDoubleTapDetector()
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: true, timestamp: 6.00), "cmd+opt")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 6.08), "cmd+opt release")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: true, hasOtherModifiers: false, timestamp: 6.18), "next down")
            expect(!d.handleFlagsChanged(keyCode: 61, optionPressed: false, hasOtherModifiers: false, timestamp: 6.24), "should not trigger")
        }

        print("PASS: All 5 RightOptionDoubleTapDetector behavior suites passed!")
    }
}
