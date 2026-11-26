//! Portable Linux timing hooks matching the subset of `framelog` called by `victory-hle`.

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy)]
pub enum T {
    DstorageUs,
    ReadUs,
    PaceUs,
}

static DSTORAGE_US: AtomicU64 = AtomicU64::new(0);

pub fn add(kind: T, us: u64) {
    if matches!(kind, T::DstorageUs) {
        DSTORAGE_US.fetch_add(us, Ordering::Relaxed);
    }
}

pub fn keep_on_slow_cores(_name: &str) {}
