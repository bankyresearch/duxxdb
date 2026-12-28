//! Shares the memory between queries when the disk may be used.
//!
//! Some steps, such as sorts, can move to the disk what they hold; others, such
//! as function calls, cannot. DataFusion's own `FairSpillPool` lets the first
//! kind fill the memory to the last byte. A sort does that by design, and then
//! the simplest function above it finds no room and fails the query. Here a
//! quarter is kept for the steps that cannot use the disk.
//!
//! `FairSpillPool` also counts steps that hold nothing, such as the first half
//! of a grouping once it has passed its rows on. The others then go to the disk
//! while much of the memory is free. Here they may borrow it, as long as every
//! step that holds nothing would still find its equal share. What they borrow
//! comes out of the quarter above, and sorts, joins and windows need that. So
//! nobody borrows while a query with one of those runs.
//!
//! A sort that used the disk then merges its files. That step does not count
//! as one that can use the disk, but asks for more until it is refused, and
//! merges in several rounds if it must. So it gets a share too.

use datafusion::common::{resources_datafusion_err, Result};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use tokio_util::sync::{CancellationToken, DropGuard};

#[derive(Debug)]
pub(crate) struct SharedPool {
    size: usize,
    /// What a merge may always have.
    aside: usize,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// Steps that can use the disk, and what they hold.
    movers: usize,
    movable: usize,
    /// The same by step, for those that hold something.
    busy: HashMap<usize, usize>,
    /// What the other steps hold.
    fixed: usize,
    /// Merges of sorted files. What they hold is part of `fixed`.
    merges: usize,
    /// Tries of queries in which nobody may borrow.
    strict: usize,
}

/// Registered by each try of a query in which nobody may borrow.
const STRICT: &str = "EqualShares";

/// The name that DataFusion's sort gives to its merge.
fn merges(consumer: &MemoryConsumer) -> bool {
    consumer.name().starts_with("ExternalSorterMerge")
}

impl State {
    fn add(&mut self, reservation: &MemoryReservation, more: usize) {
        if !reservation.consumer().can_spill() {
            self.fixed += more;
        } else if more > 0 {
            self.movable += more;
            *self.busy.entry(reservation.consumer().id()).or_default() += more;
        }
    }

    fn subtract(&mut self, reservation: &MemoryReservation, less: usize) {
        if !reservation.consumer().can_spill() {
            self.fixed -= less;
            return;
        }
        self.movable -= less;
        let id = reservation.consumer().id();
        if let Some(held) = self.busy.get_mut(&id) {
            *held -= less;
            if *held == 0 {
                self.busy.remove(&id);
            }
        }
    }
}

impl SharedPool {
    pub(crate) fn new(size: usize, aside: usize) -> Self {
        Self {
            size,
            aside,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("pool lock")
    }

    /// Kept for steps that cannot use the disk.
    fn kept(&self) -> usize {
        self.size / 4
    }
}

impl fmt::Display for SharedPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shared({} bytes)", self.size)
    }
}

impl MemoryPool for SharedPool {
    fn name(&self) -> &str {
        "shared"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        let mut state = self.state();
        state.movers += usize::from(consumer.can_spill());
        state.merges += usize::from(merges(consumer));
        state.strict += usize::from(consumer.name() == STRICT);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        let mut state = self.state();
        state.movers -= usize::from(consumer.can_spill());
        state.merges -= usize::from(merges(consumer));
        state.strict -= usize::from(consumer.name() == STRICT);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.state().add(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.state().subtract(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        let mut state = self.state();
        let free = if reservation.consumer().can_spill() {
            // An equal share each, and what idle steps leave over. Who needs
            // more moves something to the disk.
            let all = self.size - state.fixed.clamp(self.kept(), self.size);
            let share = all / state.movers.max(1);
            let others = state.busy.len()
                - usize::from(state.busy.contains_key(&reservation.consumer().id()));
            let busy = others + 1;
            let idle = state.movers.saturating_sub(busy);
            let room = self
                .size
                .saturating_sub(state.fixed + state.movable + idle * share);
            let more = match state.strict {
                0 => (all / busy).saturating_sub(reservation.size()).min(room),
                _ => 0,
            };
            share.saturating_sub(reservation.size()).max(more)
        } else {
            let all = self.size.saturating_sub(state.movable).max(self.kept());
            let free = all.saturating_sub(state.fixed);
            if merges(reservation.consumer()) {
                // All merges together get half of the memory.
                let share = (self.size / 2 / state.merges.max(1)).max(self.aside);
                free.min(share.saturating_sub(reservation.size()))
            } else {
                free
            }
        };
        if additional > free {
            return Err(resources_datafusion_err!(
                "{} needs {additional} bytes more, and {free} of {} are free for it",
                reservation.consumer().name(),
                self.size
            ));
        }
        state.add(reservation, additional);
        Ok(())
    }

    fn reserved(&self) -> usize {
        let state = self.state();
        state.movable + state.fixed
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.size)
    }
}

/// The pool as one try of a query sees it.
///
/// The tasks of a try end a little after its rows are dropped, and hold memory
/// until then. Each task and each piece of memory refers to this pool, so when
/// it is dropped, nothing of the try is left.
#[derive(Debug)]
pub(crate) struct TryPool {
    pool: Arc<dyn MemoryPool>,
    _strict: Option<MemoryReservation>,
    _gone: DropGuard,
}

impl TryPool {
    /// The pool, and a token that is cancelled once nothing uses it any more.
    /// With `borrows`, its steps may use what idle ones do not.
    pub(crate) fn new(pool: Arc<dyn MemoryPool>, borrows: bool) -> (Arc<Self>, CancellationToken) {
        let gone = CancellationToken::new();
        let _gone = gone.clone().drop_guard();
        let _strict = (!borrows).then(|| MemoryConsumer::new(STRICT).register(&pool));
        (
            Arc::new(Self {
                pool,
                _strict,
                _gone,
            }),
            gone,
        )
    }
}

impl fmt::Display for TryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.pool.fmt(f)
    }
}

impl MemoryPool for TryPool {
    fn name(&self) -> &str {
        self.pool.name()
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.pool.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.pool.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.pool.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.pool.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.pool.memory_limit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_try_is_over_when_its_last_memory_is_free() {
        let shared: Arc<dyn MemoryPool> = Arc::new(SharedPool::new(100, 10));
        let (pool, gone) = TryPool::new(shared.clone(), true);
        let pool: Arc<dyn MemoryPool> = pool;
        let held = MemoryConsumer::new("test").register(&pool);
        held.try_grow(60).unwrap();
        drop(pool);
        assert!(!gone.is_cancelled());
        assert_eq!(shared.reserved(), 60);
        drop(held);
        assert!(gone.is_cancelled());
        assert_eq!(shared.reserved(), 0);
    }

    fn release(all: &[MemoryReservation]) {
        for one in all {
            one.free();
        }
    }

    #[test]
    fn steps_borrow_what_idle_ones_do_not_use() {
        let pool: Arc<dyn MemoryPool> = Arc::new(SharedPool::new(800, 10));
        let all: Vec<_> = (0..8)
            .map(|_| MemoryConsumer::new("test").with_can_spill(true))
            .map(|c| c.register(&pool))
            .collect();
        // Three quarters are to share: 75 each. Seven idle ones leave 275.
        assert!(all[0].try_grow(276).is_err());
        all[0].try_grow(275).unwrap();
        // What is held stays, but no one can borrow when nothing is over.
        assert!(all[0].try_grow(1).is_err());
        // Every other one still gets its own share, and no more than that.
        for one in &all[1..] {
            assert!(one.try_grow(76).is_err());
            one.try_grow(75).unwrap();
        }
        assert_eq!(pool.reserved(), 800);

        // Half of them busy: 125 each, where 75 was all.
        release(&all);
        all[..4].iter().for_each(|one| one.try_grow(75).unwrap());
        for one in &all[..4] {
            one.try_grow(50).unwrap();
        }
        assert!(all[0].try_grow(1).is_err());
        assert_eq!(pool.reserved(), 500);
        // Memory taken by others is not lent.
        release(&all);
        let fixed = MemoryConsumer::new("test").register(&pool);
        fixed.try_grow(400).unwrap();
        assert!(all[0].try_grow(51).is_err());
        all[0].try_grow(50).unwrap();
        release(&all);
        drop(fixed);
        assert_eq!(pool.reserved(), 0);
        all[0].try_grow(275).unwrap();
        // Nobody borrows while a query runs that needs what is kept.
        release(&all);
        let (strict, _) = TryPool::new(pool.clone(), false);
        assert!(all[0].try_grow(76).is_err());
        all[0].try_grow(75).unwrap();
        drop(strict);
        all[0].try_grow(200).unwrap();
    }

    #[test]
    fn steps_that_cannot_use_the_disk_always_find_room() {
        let pool: Arc<dyn MemoryPool> = Arc::new(SharedPool::new(100, 10));
        let consumer = |disk| MemoryConsumer::new("test").with_can_spill(disk);
        let first = consumer(true).register(&pool);
        assert!(first.try_grow(76).is_err());
        first.try_grow(75).unwrap();
        // The share of each is smaller now, but what is held stays.
        let second = consumer(true).register(&pool);
        assert!(first.try_grow(1).is_err());
        assert!(second.try_grow(38).is_err());
        second.try_grow(37).unwrap();

        let fixed = consumer(false).register(&pool);
        assert!(fixed.try_grow(26).is_err());
        fixed.try_grow(25).unwrap();
        assert_eq!(pool.reserved(), 137);
        drop((first, second));
        fixed.try_grow(75).unwrap();
        assert!(fixed.try_grow(1).is_err());
        // Nothing is left to share.
        assert!(consumer(true).register(&pool).try_grow(1).is_err());
        drop(fixed);
        assert_eq!(pool.reserved(), 0);
        consumer(true).register(&pool).try_grow(75).unwrap();

        let merge = || MemoryConsumer::new("ExternalSorterMerge[0]").register(&pool);
        let merges: Vec<_> = (0..4).map(|_| merge()).collect();
        assert!(merges[0].try_grow(13).is_err());
        merges[0].try_grow(12).unwrap();
        let more: Vec<_> = (0..4).map(|_| merge()).collect();
        assert!(more[0].try_grow(11).is_err());
        more[0].try_grow(10).unwrap();
    }
}
