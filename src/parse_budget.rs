//! Bounded reads and cumulative allocation accounting for untrusted media.
use std::io::{self, Read};

#[derive(Clone, Debug)]
pub struct ParseBudget {
    remaining: usize,
}

impl ParseBudget {
    /// Honour the active resource policy and the memory physically available
    /// to this process. An uncapped policy cannot enlarge the address space.
    pub fn system() -> Self {
        let policy = crate::memory_budget::shared_system_policy();
        let mut limit = policy.system_ceiling().min(isize::MAX as u64);
        if policy.capacity.system_total != 0 {
            limit = limit.min(policy.capacity.system_available);
        }
        #[cfg(target_os = "linux")]
        {
            let counter = |name| {
                std::fs::read_to_string(name)
                    .ok()?
                    .trim()
                    .parse::<u64>()
                    .ok()
            };
            if let (Some(max), Some(used)) = (
                counter("/sys/fs/cgroup/memory.max"),
                counter("/sys/fs/cgroup/memory.current"),
            ) {
                limit = limit.min(max.saturating_sub(used));
            }
        }
        Self::new(limit as usize)
    }

    pub fn new(max_bytes: usize) -> Self {
        Self {
            remaining: max_bytes,
        }
    }
    pub fn remaining(&self) -> usize {
        self.remaining
    }
    pub fn limited_to(&self, limit: Option<u64>) -> Self {
        Self::new(limit.unwrap_or(u64::MAX).min(self.remaining as u64) as usize)
    }

    pub fn check(&self, bytes: usize) -> Result<(), String> {
        if bytes > self.remaining {
            Err(format!("Media operation exceeds the current memory budget ({bytes} bytes requested, {} remaining)", self.remaining))
        } else {
            Ok(())
        }
    }

    pub fn claim(&mut self, bytes: usize) -> Result<(), String> {
        self.check(bytes)?;
        self.remaining -= bytes;
        Ok(())
    }

    pub fn claim_items<T>(&mut self, count: usize) -> Result<(), String> {
        self.claim(
            count
                .checked_mul(size_of::<T>())
                .ok_or("Media allocation size overflow")?,
        )
    }

    /// Grow an initially empty, budget-owned vector. Charge capacity, not
    /// just its logical length, and never let geometric growth bypass the limit.
    pub fn reserve<T>(&mut self, values: &mut Vec<T>, additional: usize) -> Result<(), String> {
        let needed = values
            .len()
            .checked_add(additional)
            .ok_or("Media element count overflow")?;
        let old = values.capacity();
        if needed <= old {
            return Ok(());
        }
        let maximum = old.saturating_add(self.remaining / size_of::<T>().max(1));
        let target = needed.max(old.saturating_mul(2).min(maximum));
        self.check(
            (target - old)
                .checked_mul(size_of::<T>())
                .ok_or("Media allocation size overflow")?,
        )?;
        values
            .try_reserve_exact(target - values.len())
            .map_err(|_| "Media allocation failed")?;
        self.claim_items::<T>(values.capacity() - old)
    }

    pub fn push<T>(&mut self, values: &mut Vec<T>, value: T) -> Result<(), String> {
        self.reserve(values, 1)?;
        values.push(value);
        Ok(())
    }
}

pub struct BoundedReader<R> {
    inner: R,
    remaining: usize,
}

impl<R: Read> BoundedReader<R> {
    pub fn new(inner: R, max_bytes: usize) -> Self {
        Self {
            inner,
            remaining: max_bytes,
        }
    }
    pub fn remaining(&self) -> usize {
        self.remaining
    }
    pub fn read_exact_vec(&mut self, len: usize, max_len: usize) -> Result<Vec<u8>, String> {
        if len > max_len || len > self.remaining {
            return Err("Media read limit exceeded".into());
        }
        let mut bytes = Vec::new();
        // A short source (including a concurrently truncated file) cannot
        // force a reservation for the full declared length.
        let mut buffer = [0u8; 8192];
        let mut budget = ParseBudget::new(len);
        while bytes.len() < len {
            let n = (len - bytes.len()).min(buffer.len());
            self.read_exact(&mut buffer[..n])
                .map_err(|e| e.to_string())?;
            budget.reserve(&mut bytes, n)?;
            bytes.extend_from_slice(&buffer[..n]);
        }
        Ok(bytes)
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let len = bytes.len().min(self.remaining);
        if len == 0 {
            return Ok(0);
        }
        let n = self.inner.read(&mut bytes[..len])?;
        self.remaining -= n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_reads_reject_oversize_before_allocating() {
        let mut reader = BoundedReader::new(&b"abc"[..], 3);
        assert!(reader.read_exact_vec(4, usize::MAX).is_err());
        assert_eq!(reader.read_exact_vec(2, 2).unwrap(), b"ab");
        assert!(reader.read_exact_vec(2, 2).is_err());
    }
    #[test]
    fn cumulative_budget_cannot_wrap() {
        let mut budget = ParseBudget::new(3);
        budget.claim(2).unwrap();
        assert!(budget.claim(2).is_err());
        assert_eq!(budget.remaining(), 1);
    }
    #[test]
    fn short_input_charges_only_the_consumed_range() {
        let mut reader = BoundedReader::new(&b"ab"[..], usize::MAX);
        assert!(reader.read_exact_vec(usize::MAX, usize::MAX).is_err());
        assert_eq!(reader.remaining(), usize::MAX - 2);
    }
    #[test]
    fn indexed_growth_obeys_tight_byte_limits() {
        let mut budget = ParseBudget::new(3 * size_of::<u64>());
        let mut index = Vec::new();
        for i in 0..3u64 {
            budget.push(&mut index, i).unwrap();
        }
        assert!(budget.push(&mut index, 3).is_err());
        assert!(budget.claim_items::<u64>(usize::MAX).is_err());
        assert_eq!(index, [0, 1, 2]);
        assert_eq!(budget.remaining(), 0);
    }
}
