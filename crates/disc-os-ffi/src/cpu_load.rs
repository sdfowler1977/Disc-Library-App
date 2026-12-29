//! System CPU time accounting shared by every performance reader.
//!
//! The capture performance monitor needs one honest number: how busy the
//! whole machine is between two instants. Linux answers it from the
//! aggregate `/proc/stat` row; Windows answers it from `GetSystemTimes`.
//! Every other platform reports `None` — missing telemetry is never
//! fabricated as zero.

/// One CPU time snapshot: cumulative jiffies the kernel accounted for idle
/// time, kernel time and user time (including iowait in idle where the
/// platform reports it separately).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuTimes {
    /// Cumulative idle time.
    pub idle: u64,
    /// Cumulative kernel time.
    pub kernel: u64,
    /// Cumulative user time.
    pub user: u64,
}

/// Read one whole-machine CPU time snapshot, or `None` when the platform
/// does not expose one.
pub fn system_cpu_times() -> Option<CpuTimes> {
    platform_cpu_times()
}

/// The busy fraction between two snapshots, in percent, or `None` when the
/// counters did not advance (the first sample of a meter, or a platform that
/// reports frozen clocks).
pub fn busy_percent_between(previous: CpuTimes, current: CpuTimes) -> Option<f64> {
    let idle_delta = current.idle.checked_sub(previous.idle)? as f64;
    let kernel_delta = current.kernel.checked_sub(previous.kernel)? as f64;
    let user_delta = current.user.checked_sub(previous.user)? as f64;
    let total = idle_delta + kernel_delta + user_delta;
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let busy = (total - idle_delta) / total * 100.0;
    Some(busy.clamp(0.0, 100.0))
}

#[cfg(target_os = "linux")]
fn platform_cpu_times() -> Option<CpuTimes> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let first = text.lines().next()?;
    let fields = first.split_whitespace();
    // The aggregate row is "cpu  user nice system idle iowait irq softirq
    // steal guest guest_nice"; anything past idle plus its wait siblings is
    // busy time the kernel already folded into the user/system columns.
    let numbers: Vec<u64> = fields
        .skip(1)
        .map(|field| field.parse::<u64>())
        .collect::<Result<_, _>>()
        .ok()?;
    if numbers.len() < 4 {
        return None;
    }
    let user = numbers[0];
    let nice = if numbers.len() > 1 { numbers[1] } else { 0 };
    let system = numbers[2];
    let idle = numbers[3];
    let iowait = if numbers.len() > 4 { numbers[4] } else { 0 };
    let irq = if numbers.len() > 5 { numbers[5] } else { 0 };
    let softirq = if numbers.len() > 6 { numbers[6] } else { 0 };
    let steal = if numbers.len() > 7 { numbers[7] } else { 0 };
    Some(CpuTimes {
        idle: idle + iowait,
        kernel: system + irq + softirq + steal,
        user: user + nice,
    })
}

#[cfg(windows)]
fn platform_cpu_times() -> Option<CpuTimes> {
    let mut idle = sys_windows::FILETIME::default();
    let mut kernel = sys_windows::FILETIME::default();
    let mut user = sys_windows::FILETIME::default();
    let ok = unsafe { sys_windows::GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    if ok == 0 {
        return None;
    }
    // GetSystemTimes includes idle time in the kernel counter.
    split_system_times(idle.ticks(), kernel.ticks(), user.ticks())
}

#[cfg(any(windows, test))]
fn split_system_times(idle: u64, kernel: u64, user: u64) -> Option<CpuTimes> {
    Some(CpuTimes {
        idle,
        kernel: kernel.checked_sub(idle)?,
        user,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn platform_cpu_times() -> Option<CpuTimes> {
    None
}

#[cfg(windows)]
mod sys_windows {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FILETIME {
        pub low: u32,
        pub high: u32,
    }

    impl FILETIME {
        pub fn ticks(self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetSystemTimes(
            idle: *mut FILETIME,
            kernel: *mut FILETIME,
            user: *mut FILETIME,
        ) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_percent_measures_the_delta() {
        let previous = CpuTimes {
            idle: 100,
            kernel: 50,
            user: 50,
        };
        let current = CpuTimes {
            idle: 180,
            kernel: 80,
            user: 90,
        };
        // 80 idle, 30 kernel and 40 user ticks elapsed.
        let percent = busy_percent_between(previous, current).expect("delta");
        assert!((percent - 100.0 * 70.0 / 150.0).abs() < 0.001, "{percent}");
        assert_eq!(busy_percent_between(current, previous), None);
    }

    #[test]
    fn inclusive_kernel_time_counts_idle_only_once() {
        let previous = split_system_times(100, 150, 50).unwrap();
        let current = split_system_times(180, 240, 60).unwrap();
        assert_eq!(busy_percent_between(previous, current), Some(20.0));
    }

    #[test]
    fn frozen_counters_report_unmeasured() {
        let sample = CpuTimes {
            idle: 10,
            kernel: 10,
            user: 10,
        };
        assert_eq!(busy_percent_between(sample, sample), None);
    }

    #[test]
    fn idle_machine_reports_zero() {
        let previous = CpuTimes {
            idle: 0,
            kernel: 0,
            user: 0,
        };
        let current = CpuTimes {
            idle: 100,
            kernel: 0,
            user: 0,
        };
        assert_eq!(busy_percent_between(previous, current), Some(0.0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_stat_reads_the_aggregate_row() {
        if let Some(times) = platform_cpu_times() {
            assert!(times.idle + times.kernel + times.user > 0);
        }
    }
}
