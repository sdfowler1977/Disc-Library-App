//! On the Windows GNU runtime, the main thread starts with extended x87
//! precision and new threads can start with double precision. Some math
//! functions used for compressor gain still use x87 intermediates.

use std::arch::asm;
use std::marker::PhantomData;

const EXTENDED: u16 = 0x0300;

fn control_word() -> u16 {
    let mut word = 0u16;
    // SAFETY: FNSTCW writes one u16 to this live, aligned local.
    unsafe { asm!("fnstcw [{}]", in(reg) &mut word, options(nostack, preserves_flags)) };
    word
}

fn load_word(word: u16) {
    // SAFETY: FLDCW reads one live u16. The private callers only restore
    // the current thread's word or change its precision to a valid mode.
    unsafe { asm!("fldcw [{}]", in(reg) &word, options(nostack, preserves_flags)) };
}

/// Keep track processing independent of the calling thread. The guard
/// cannot migrate and restores the original mode on errors and unwinding.
#[must_use]
pub fn track_precision() -> impl Drop {
    struct Restore(u16, PhantomData<*mut ()>);
    impl Drop for Restore {
        fn drop(&mut self) {
            load_word(self.0);
        }
    }
    let original = control_word();
    load_word(original | EXTENDED);
    Restore(original, PhantomData)
}

#[test]
fn audio_workers_use_extended_precision_and_restore_the_callers_mode() {
    std::thread::spawn(|| {
        let double = (control_word() & !EXTENDED) | 0x0200;
        load_word(double);
        {
            let _track = track_precision();
            assert_eq!(control_word(), double | EXTENDED);
            let nested = track_precision();
            drop(nested);
            assert_eq!(control_word(), double | EXTENDED);
        }
        assert_eq!(control_word(), double);
    })
    .join()
    .unwrap();
}
