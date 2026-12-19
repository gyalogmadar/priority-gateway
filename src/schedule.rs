//! Admission for the in-flight slots.
//!
//! The backend runs up to `slots` requests at once and keeps a FIFO of its
//! own for the rest. A request forwarded early would be scheduled there,
//! where this process can no longer reorder it. Reservations therefore stay
//! here until a slot is free. An in-flight request is never cancelled from
//! here.
//!
//! Two modes share those slots out, and the mode can change while running:
//! - `priority`: the owner takes every free slot first; guests run only once
//!   the owner has nothing running or uploading and has been idle for `idle_hold`.
//! - `fair`: guests get half the slots (rounded down) and the owner the rest,
//!   so with two slots each side has one. A share nobody is using is lent to
//!   the other side once its own side has been quiet for `lend_after` (while
//!   an actively running owner never has its share lent out, and at least
//!   `min_owner_reserve` owner slot(s) remain unlent for a returning owner);
//!   the next slot that frees up goes back to the side under its share.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tokio::sync::{oneshot, Notify};
use tracing::{debug, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Owner,
    Guest,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Owner => "owner",
            Role::Guest => "guest",
        }
    }

    fn other(self) -> Role {
        match self {
            Role::Owner => Role::Guest,
            Role::Guest => Role::Owner,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Priority,
    Fair,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Priority => "priority",
            Mode::Fair => "fair",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "priority" => Some(Mode::Priority),
            "fair" => Some(Mode::Fair),
            _ => None,
        }
    }
}

/// Fair mode needs at least two slots: with one, a guest share would be zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeedsTwoSlots;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFull;

#[derive(Debug)]
pub enum AdmitError {
    ClientClosed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub mode: Mode,
    pub parallelism: usize,
    pub owner_queue_limit: usize,
    pub guest_queue_limit: usize,
    pub inflight_owner: usize,
    pub inflight_guest: usize,
    pub owner_waiting: usize,
    pub guest_waiting: usize,
    pub owner_idle: Option<Duration>,
    /// Age of each in-flight request, oldest first.
    pub inflight_ages: Vec<(Role, Duration)>,
}

/// Default number of owner slots held back from guest borrowing in `fair` mode.
pub fn default_min_owner_reserve(parallelism: usize) -> usize {
    if parallelism >= 2 { 1 } else { 0 }
}

struct Entry {
    id: u64,
    role: Role,
    state: EntryState,
}

enum EntryState {
    Reading,
    Waiting(oneshot::Sender<()>),
}

/// A granted slot. `id` is the reservation's, so whoever holds the
/// reservation or its permit can always give back exactly this slot.
struct Slot {
    id: u64,
    role: Role,
    since: Instant,
}

struct Inner {
    entries: VecDeque<Entry>,
    inflight: Vec<Slot>,
    slots: usize,
    mode: Mode,
    last_owner_done: Option<Instant>,
    last_guest_done: Option<Instant>,
    next_id: u64,
    owner_limit: usize,
    guest_limit: usize,
    idle_hold: Duration,
    lend_after: Duration,
    min_owner_reserve: usize,
}

enum Pump {
    Sleep(Duration),
    Idle,
}

impl Inner {
    fn count(&self, role: Role) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.role == role)
            .count()
    }

    fn limit(&self, role: Role) -> usize {
        match role {
            Role::Owner => self.owner_limit,
            Role::Guest => self.guest_limit,
        }
    }

    fn try_reserve(&mut self, role: Role) -> Result<u64, QueueFull> {
        if self.count(role) >= self.limit(role) {
            return Err(QueueFull);
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.entries.push_back(Entry {
            id,
            role,
            state: EntryState::Reading,
        });
        Ok(id)
    }

    fn mark_ready(&mut self, id: u64, tx: oneshot::Sender<()>) -> bool {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) else {
            return false;
        };
        entry.state = EntryState::Waiting(tx);
        true
    }

    fn cancel(&mut self, id: u64) -> bool {
        let before = self.entries.len();
        self.entries.retain(|entry| entry.id != id);
        self.entries.len() != before
    }

    /// Give back the slot granted to reservation `id`. Returns false when it
    /// holds none (never granted, or already given back).
    /// Free a slot. `used` says whether a request actually ran in it: a slot
    /// handed back unused (its client left as it was granted) must not count
    /// as that side's activity, or it would restart the idle hold and the lend
    /// timer for a request that never ran.
    fn release(&mut self, id: u64, now: Instant, used: bool) -> bool {
        let Some(index) = self.inflight.iter().position(|slot| slot.id == id) else {
            return false;
        };
        let slot = self.inflight.remove(index);
        if used {
            match slot.role {
                Role::Owner => self.last_owner_done = Some(now),
                Role::Guest => self.last_guest_done = Some(now),
            }
        }
        true
    }

    /// The last time `role` started or finished a request, if it ever has.
    fn last_active(&self, role: Role) -> Option<Instant> {
        let started = self
            .inflight
            .iter()
            .filter(|slot| slot.role == role)
            .map(|slot| slot.since)
            .max();
        match (self.last_done(role), started) {
            (Some(done), Some(started)) => Some(done.max(started)),
            (done, started) => done.or(started),
        }
    }

    fn running(&self, role: Role) -> usize {
        self.inflight
            .iter()
            .filter(|slot| slot.role == role)
            .count()
    }

    fn share(&self, role: Role) -> usize {
        let guest = self.slots / 2;
        match role {
            Role::Owner => self.slots - guest,
            Role::Guest => guest,
        }
    }

    fn last_done(&self, role: Role) -> Option<Instant> {
        match role {
            Role::Owner => self.last_owner_done,
            Role::Guest => self.last_guest_done,
        }
    }

    fn has_ready(&self, role: Role) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.role == role && matches!(entry.state, EntryState::Waiting(_)))
    }

    fn has_owner(&self) -> bool {
        self.entries.iter().any(|entry| entry.role == Role::Owner)
    }

    fn pop_ready(&mut self, role: Role) -> Option<Entry> {
        let index = self.entries.iter().position(|entry| {
            entry.role == role && matches!(entry.state, EntryState::Waiting(_))
        })?;
        self.entries.remove(index)
    }

    fn grant(&mut self, entry: Entry, now: Instant) -> bool {
        let EntryState::Waiting(tx) = entry.state else {
            return false;
        };
        if tx.send(()).is_err() {
            return false;
        }
        self.inflight.push(Slot {
            id: entry.id,
            role: entry.role,
            since: now,
        });
        true
    }

    fn pump(&mut self, now: Instant) -> Pump {
        match self.mode {
            Mode::Fair if self.slots >= 2 => self.pump_fair(now),
            _ => self.pump_priority(now),
        }
    }

    /// Grant waiters while a slot is free. Any owner in flight, queued, or
    /// still uploading blocks guests. Guests also wait out `idle_hold` after
    /// the owner's last request so a gap between the owner's calls does not
    /// start a guest job.
    fn pump_priority(&mut self, now: Instant) -> Pump {
        while self.inflight.len() < self.slots {
            if let Some(entry) = self.pop_ready(Role::Owner) {
                self.grant(entry, now);
                continue;
            }
            if self.has_owner() || self.running(Role::Owner) > 0 {
                return Pump::Idle;
            }
            if let Some(done) = self.last_owner_done {
                // A hold too long to represent never ends.
                let Some(ready_at) = done.checked_add(self.idle_hold) else {
                    return Pump::Idle;
                };
                if now < ready_at
                    && self.entries.iter().any(|entry| {
                        entry.role == Role::Guest && matches!(entry.state, EntryState::Waiting(_))
                    })
                {
                    return Pump::Sleep(ready_at - now);
                }
                if now < ready_at {
                    return Pump::Idle;
                }
            }
            if let Some(entry) = self.pop_ready(Role::Guest) {
                self.grant(entry, now);
                continue;
            }
            return Pump::Idle;
        }
        Pump::Idle
    }

    /// Grant waiters while a slot is free. A side under its share (guests:
    /// half the slots rounded down, the owner: the rest) is served first, so a
    /// lent slot comes back with the next request that finishes.
    ///
    /// Unused slots of the other side's share may be lent once that side has
    /// been quiet for `lend_after`, subject to three safeguards:
    /// - An actively running owner (`running(Owner) > 0`) never has its unused
    ///   share lent to guests (guests still receive their own `share(Guest)`).
    /// - At least `min_owner_reserve` (clamped to `share(Owner)`) of the
    ///   owner's share is never lent to guests, capping simultaneous guest
    ///   slots to `slots - min_owner_reserve.min(share(Owner))` so a returning
    ///   owner gets immediate admission without waiting on long guest jobs.
    /// - Queued/uploading entries (`count(lender)`) reserve only `count(lender)`
    ///   slots of `lender`'s share rather than blocking the entire half.
    ///
    /// Neither `idle_hold` nor an owner upload holds a guest's own share back.
    fn pump_fair(&mut self, now: Instant) -> Pump {
        let mut wake: Option<Instant> = None;
        'fill: while self.inflight.len() < self.slots {
            for role in [Role::Owner, Role::Guest] {
                if self.running(role) < self.share(role) {
                    if let Some(entry) = self.pop_ready(role) {
                        self.grant(entry, now);
                        continue 'fill;
                    }
                }
            }
            for borrower in [Role::Owner, Role::Guest] {
                let lender = borrower.other();
                let lender_share = self.share(lender);
                let lender_running = self.running(lender);
                // Do not strip unused owner slots while the owner is actively running.
                if lender == Role::Owner && lender_running > 0 {
                    continue;
                }
                if lender_running >= lender_share || !self.has_ready(borrower) {
                    continue;
                }
                let lender_queued = self.count(lender);
                let lender_reserve = match lender {
                    Role::Owner => self.min_owner_reserve.min(lender_share),
                    Role::Guest => 0,
                };
                // Hold slots for the lender's running + uploading/queued
                // requests, plus `min_owner_reserve` for the owner. Only the
                // remaining slots of `lender_share` are lendable.
                let lender_keep = (lender_running + lender_queued)
                    .max(lender_running + lender_reserve)
                    .min(lender_share);
                if self.running(borrower) + lender_keep >= self.slots {
                    continue;
                }
                // The lender must have been quiet (started and finished nothing)
                // for lend_after; one that has never run lends at once. A delay
                // too long to represent never lends.
                let lend_at = match self.last_active(lender) {
                    None => now,
                    Some(active) => match active.checked_add(self.lend_after) {
                        Some(at) => at,
                        None => continue,
                    },
                };
                if now >= lend_at {
                    if let Some(entry) = self.pop_ready(borrower) {
                        self.grant(entry, now);
                        continue 'fill;
                    }
                }
                wake = Some(wake.map_or(lend_at, |at| at.min(lend_at)));
            }
            break;
        }
        match wake {
            Some(at) if at > now => Pump::Sleep(at - now),
            _ => Pump::Idle,
        }
    }

    fn set_mode(&mut self, mode: Mode) -> Result<Mode, NeedsTwoSlots> {
        if mode == Mode::Fair && self.slots < 2 {
            return Err(NeedsTwoSlots);
        }
        Ok(std::mem::replace(&mut self.mode, mode))
    }

    fn set_parallelism(&mut self, new_parallelism: usize) -> usize {
        let clamped = new_parallelism.max(1);
        let previous = std::mem::replace(&mut self.slots, clamped);
        if clamped < 2 && self.mode == Mode::Fair {
            self.mode = Mode::Priority;
        }
        previous
    }

    #[cfg(test)]
    fn set_min_owner_reserve(&mut self, reserve: usize) -> usize {
        std::mem::replace(&mut self.min_owner_reserve, reserve)
    }

    fn snapshot(&self, now: Instant) -> Snapshot {
        let inflight_owner = self.running(Role::Owner);
        let mut inflight_ages: Vec<(Role, Duration)> = self
            .inflight
            .iter()
            .map(|slot| (slot.role, now.saturating_duration_since(slot.since)))
            .collect();
        inflight_ages.sort_by_key(|a| std::cmp::Reverse(a.1));
        let inflight_guest = self.inflight.len() - inflight_owner;
        let owner_idle = if inflight_owner > 0 {
            None
        } else {
            self.last_owner_done
                .map(|done| now.saturating_duration_since(done))
        };
        Snapshot {
            mode: self.mode,
            parallelism: self.slots,
            owner_queue_limit: self.owner_limit,
            guest_queue_limit: self.guest_limit,
            inflight_owner,
            inflight_guest,
            owner_waiting: self.count(Role::Owner),
            guest_waiting: self.count(Role::Guest),
            owner_idle,
            inflight_ages,
        }
    }
}

#[derive(Clone)]
pub struct Scheduler {
    inner: Arc<Mutex<Inner>>,
    notify: Arc<Notify>,
}

impl Scheduler {
    pub fn new(
        owner_limit: usize,
        guest_limit: usize,
        idle_hold: Duration,
        lend_after: Duration,
        slots: usize,
        mode: Mode,
    ) -> Self {
        debug_assert!(slots >= 1, "scheduler needs at least one slot");
        let slots = slots.max(1);
        Self {
            inner: Arc::new(Mutex::new(Inner {
                entries: VecDeque::new(),
                inflight: Vec::new(),
                slots,
                mode,
                last_owner_done: None,
                last_guest_done: None,
                next_id: 1,
                owner_limit,
                guest_limit,
                idle_hold,
                lend_after,
                min_owner_reserve: default_min_owner_reserve(slots),
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Builder-style configuration for `min_owner_reserve` (owner slots held
    /// back from guest borrowing in `fair` mode).
    pub fn with_min_owner_reserve(self, min_owner_reserve: usize) -> Self {
        self.lock().min_owner_reserve = min_owner_reserve;
        self
    }

    pub fn try_reserve(&self, role: Role) -> Result<Reservation, QueueFull> {
        let id = self.lock().try_reserve(role)?;
        Ok(Reservation {
            scheduler: self.clone(),
            id,
            role,
            armed: true,
        })
    }

    pub fn snapshot(&self) -> Snapshot {
        self.lock().snapshot(Instant::now())
    }

    /// Current scheduling mode without allocating a full `Snapshot`.
    pub fn mode(&self) -> Mode {
        self.lock().mode
    }

    /// Current live parallelism (maximum concurrent in-flight slots).
    pub fn parallelism(&self) -> usize {
        self.lock().slots
    }

    /// Current `min_owner_reserve` setting.
    pub fn min_owner_reserve(&self) -> usize {
        self.lock().min_owner_reserve
    }

    /// Switch modes now and return the previous one. Requests in flight keep
    /// running; only who gets the next free slot changes.
    pub fn set_mode(&self, mode: Mode) -> Result<Mode, NeedsTwoSlots> {
        let previous = self.lock().set_mode(mode)?;
        self.wake();
        Ok(previous)
    }

    /// Update the live slot cap (clamped to `>= 1`), wake the pump so newly
    /// available slots dispatch immediately, and return the previous cap.
    /// Shrinking below the current in-flight count leaves active requests
    /// running and pauses new admissions until in-flight drops below the cap.
    /// If shrunk to `1` while in `Fair` mode, mode falls back to `Priority`.
    pub fn set_parallelism(&self, new_parallelism: usize) -> usize {
        let previous = self.lock().set_parallelism(new_parallelism);
        self.wake();
        previous
    }

    /// Update `min_owner_reserve`, wake the pump, and return the previous value.
    #[cfg(test)]
    pub fn set_min_owner_reserve(&self, reserve: usize) -> usize {
        let previous = self.lock().set_min_owner_reserve(reserve);
        self.wake();
        previous
    }

    pub fn spawn_pump(&self) {
        let scheduler = self.clone();
        tokio::spawn(async move {
            scheduler.pump_loop().await;
        });
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn wake(&self) {
        // notify_one stores a permit when the pump is not yet waiting, so an
        // admit that races with task startup is not lost.
        self.notify.notify_one();
    }

    async fn pump_loop(&self) {
        loop {
            loop {
                let action = self.lock().pump(Instant::now());
                match action {
                    Pump::Idle => break,
                    Pump::Sleep(duration) => {
                        tokio::select! {
                            _ = tokio::time::sleep(duration) => {}
                            _ = self.notify.notified() => {}
                        }
                    }
                }
            }
            self.notify.notified().await;
        }
    }
}

pub struct Reservation {
    scheduler: Scheduler,
    id: u64,
    role: Role,
    armed: bool,
}

impl Reservation {
    pub async fn admit(mut self, closed: &crate::net::ConnWatch) -> Result<Permit, AdmitError> {
        let (tx, mut rx) = oneshot::channel();
        if !self.scheduler.lock().mark_ready(self.id, tx) {
            self.armed = false;
            return Err(AdmitError::Cancelled);
        }
        self.scheduler.wake();

        let granted = tokio::select! {
            biased;
            _ = closed.until_closed() => rx.try_recv().is_ok(),
            result = &mut rx => result.is_ok(),
        };

        if granted {
            self.armed = false;
            return Ok(Permit {
                scheduler: self.scheduler.clone(),
                id: self.id,
                role: self.role,
                released: false,
                used: true,
            });
        }
        Err(AdmitError::ClientClosed)
    }
}

impl Drop for Reservation {
    /// A reservation that never became a permit leaves the queue. If the pump
    /// granted it a slot in the meantime (the client went away just as the
    /// slot came free, or the request future was dropped before it saw the
    /// grant), that slot is given back here; otherwise it would stay taken
    /// with nothing running in it.
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut inner = self.scheduler.lock();
        let cancelled = inner.cancel(self.id);
        let given_back = !cancelled && inner.release(self.id, Instant::now(), false);
        drop(inner);
        if given_back {
            warn!(
                role = self.role.as_str(),
                "slot granted to a request that left before using it; given back"
            );
        }
        if cancelled || given_back {
            self.scheduler.wake();
        }
    }
}

pub struct Permit {
    scheduler: Scheduler,
    id: u64,
    role: Role,
    released: bool,
    used: bool,
}

impl Permit {
    pub fn role(&self) -> Role {
        self.role
    }
}

impl Permit {
    /// Hand the slot back without running a request in it (the client left as
    /// its slot came free). Unlike a finished request, this does not count as
    /// activity for the idle hold or the lend timer.
    pub fn give_back_unused(mut self) {
        self.used = false;
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let released = self
            .scheduler
            .lock()
            .release(self.id, Instant::now(), self.used);
        if !released {
            debug!(
                role = self.role.as_str(),
                "permit dropped without a matching in-flight slot"
            );
        }
        self.scheduler.wake();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scheduler() -> (Inner, Instant) {
        scheduler_with(1, 1)
    }

    fn scheduler_with(slots: usize, guest_limit: usize) -> (Inner, Instant) {
        let now = Instant::now();
        let inner = Inner {
            entries: VecDeque::new(),
            inflight: Vec::new(),
            slots,
            mode: Mode::Priority,
            last_owner_done: None,
            last_guest_done: None,
            next_id: 1,
            owner_limit: 2,
            guest_limit,
            idle_hold: Duration::from_secs(45),
            lend_after: Duration::from_secs(5),
            min_owner_reserve: default_min_owner_reserve(slots),
        };
        (inner, now)
    }

    fn roles(inner: &Inner) -> Vec<Role> {
        inner.inflight.iter().map(|slot| slot.role).collect()
    }

    fn release_any(inner: &mut Inner, role: Role, now: Instant) {
        let id = inner
            .inflight
            .iter()
            .find(|slot| slot.role == role)
            .expect("a slot of that role is in flight")
            .id;
        assert!(inner.release(id, now, true));
    }

    fn ready(inner: &mut Inner, id: u64) -> oneshot::Receiver<()> {
        let (tx, rx) = oneshot::channel();
        assert!(inner.mark_ready(id, tx));
        rx
    }

    #[test]
    fn guest_runs_immediately_when_owner_has_never_used_the_slot() {
        let (mut inner, now) = scheduler();
        let id = inner.try_reserve(Role::Guest).unwrap();
        let mut rx = ready(&mut inner, id);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert_eq!(roles(&inner), vec![Role::Guest]);
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn owner_jumps_a_queued_guest_but_not_an_in_flight_one() {
        let (mut inner, now) = scheduler();
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());

        let guest_waiting = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_waiting_rx = ready(&mut inner, guest_waiting);
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_err());
        assert!(guest_waiting_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Guest]);

        release_any(&mut inner, Role::Guest, now);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
        assert!(guest_waiting_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner]);
    }

    #[test]
    fn idle_hold_blocks_the_next_guest_until_it_expires() {
        let (mut inner, now) = scheduler();
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
        release_any(&mut inner, Role::Owner, now);

        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        match inner.pump(now + Duration::from_secs(10)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(35)),
            Pump::Idle => panic!("guest was admitted during the hold"),
        }
        assert!(guest_rx.try_recv().is_err());
        assert!(roles(&inner).is_empty());

        assert!(matches!(
            inner.pump(now + Duration::from_secs(45)),
            Pump::Idle
        ));
        assert_eq!(roles(&inner), vec![Role::Guest]);
        assert!(guest_rx.try_recv().is_ok());
    }

    #[test]
    fn owner_upload_blocks_a_guest_until_the_owner_cancels() {
        let (mut inner, now) = scheduler();
        let _owner = inner.try_reserve(Role::Owner).unwrap();
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(guest_rx.try_recv().is_err());
        assert!(roles(&inner).is_empty());

        assert!(inner.cancel(1));
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert_eq!(roles(&inner), vec![Role::Guest]);
    }

    #[test]
    fn queue_limit_frees_when_the_reservation_is_cancelled() {
        let (mut inner, _) = scheduler();
        let first = inner.try_reserve(Role::Guest).unwrap();
        assert!(inner.try_reserve(Role::Guest).is_err());
        assert!(inner.cancel(first));
        assert!(inner.try_reserve(Role::Guest).is_ok());
    }

    #[test]
    fn two_slots_run_two_guests_concurrently() {
        let (mut inner, now) = scheduler_with(2, 2);
        let first = inner.try_reserve(Role::Guest).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Guest).unwrap();
        let mut second_rx = ready(&mut inner, second);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Guest, Role::Guest]);
    }

    #[test]
    fn owner_takes_the_second_slot_before_a_queued_guest() {
        let (mut inner, now) = scheduler_with(2, 2);
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());

        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        let guest_waiting = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_waiting_rx = ready(&mut inner, guest_waiting);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
        assert!(guest_waiting_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Guest, Role::Owner]);
    }

    #[test]
    fn idle_hold_gates_every_free_slot_for_guests() {
        let (mut inner, now) = scheduler_with(2, 2);
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
        release_any(&mut inner, Role::Owner, now);

        let first = inner.try_reserve(Role::Guest).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Guest).unwrap();
        let mut second_rx = ready(&mut inner, second);
        match inner.pump(now + Duration::from_secs(10)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(35)),
            Pump::Idle => panic!("a guest was admitted during the hold"),
        }
        assert!(first_rx.try_recv().is_err());
        assert!(second_rx.try_recv().is_err());

        assert!(matches!(
            inner.pump(now + Duration::from_secs(45)),
            Pump::Idle
        ));
        assert_eq!(roles(&inner), vec![Role::Guest, Role::Guest]);
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_ok());
    }

    #[test]
    fn releasing_one_slot_admits_the_next_waiter() {
        let (mut inner, now) = scheduler();
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        inner.pump(now);
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_err());
        release_any(&mut inner, Role::Owner, now);
        assert!(roles(&inner).is_empty());
        inner.pump(now);
        assert!(second_rx.try_recv().is_ok());
    }

    #[test]
    fn owner_upload_blocks_guests_even_with_two_slots() {
        let (mut inner, now) = scheduler_with(2, 1);
        let _owner = inner.try_reserve(Role::Owner).unwrap();
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(guest_rx.try_recv().is_err());
        assert!(roles(&inner).is_empty());
    }

    #[test]
    fn dead_waiter_does_not_stick_the_slot() {
        let (mut inner, now) = scheduler();
        let id = inner.try_reserve(Role::Guest).unwrap();
        let rx = ready(&mut inner, id);
        drop(rx);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(roles(&inner).is_empty());

        let id = inner.try_reserve(Role::Owner).unwrap();
        let mut rx = ready(&mut inner, id);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert_eq!(roles(&inner), vec![Role::Owner]);
        assert!(rx.try_recv().is_ok());
    }

    fn fair(slots: usize) -> (Inner, Instant) {
        let (mut inner, now) = scheduler_with(slots, 4);
        inner.owner_limit = 4;
        inner.set_mode(Mode::Fair).unwrap();
        (inner, now)
    }

    #[test]
    fn fair_mode_gives_a_waiting_guest_the_second_slot_before_the_owner() {
        let (mut inner, now) = fair(2);
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        inner.pump(now);
        assert!(first_rx.try_recv().is_ok());

        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(guest_rx.try_recv().is_ok());
        assert!(owner_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Guest]);

        release_any(&mut inner, Role::Owner, now);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
    }

    #[test]
    fn fair_mode_lends_a_quiet_guest_share_once_lend_after_has_passed() {
        let (mut inner, now) = fair(2);
        inner.last_guest_done = Some(now);
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        match inner.pump(now + Duration::from_secs(1)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(4)),
            Pump::Idle => panic!("expected a timer for the loan"),
        }
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_err());

        assert!(matches!(
            inner.pump(now + Duration::from_secs(5)),
            Pump::Idle
        ));
        assert!(second_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Owner]);
    }

    #[test]
    fn fair_mode_lends_at_once_when_the_other_side_has_not_run_yet() {
        let (mut inner, now) = fair(2);
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_ok());
    }

    #[test]
    fn a_lent_slot_goes_back_to_the_lender_when_a_request_finishes() {
        let (mut inner, now) = fair(2);
        let a = inner.try_reserve(Role::Owner).unwrap();
        let _a_rx = ready(&mut inner, a);
        let b = inner.try_reserve(Role::Owner).unwrap();
        let _b_rx = ready(&mut inner, b);
        inner.pump(now);
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Owner]);

        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_err());

        release_any(&mut inner, Role::Owner, now);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());
        assert!(owner_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Guest]);
    }

    #[test]
    fn a_guest_borrows_the_owners_quiet_share_when_reserve_is_zero() {
        let (mut inner, now) = fair(2);
        inner.min_owner_reserve = 0;
        inner.last_owner_done = Some(now);
        let first = inner.try_reserve(Role::Guest).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Guest).unwrap();
        let mut second_rx = ready(&mut inner, second);
        assert!(matches!(inner.pump(now), Pump::Sleep(_)));
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_err());
        inner.pump(now + Duration::from_secs(5));
        assert!(second_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Guest, Role::Guest]);
    }

    #[test]
    fn nothing_is_lent_while_the_lender_is_uploading_a_request() {
        let (mut inner, now) = fair(2);
        let a = inner.try_reserve(Role::Owner).unwrap();
        let _a_rx = ready(&mut inner, a);
        inner.pump(now);
        let uploading = inner.try_reserve(Role::Guest).unwrap();
        let b = inner.try_reserve(Role::Owner).unwrap();
        let mut b_rx = ready(&mut inner, b);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(b_rx.try_recv().is_err());

        let mut guest_rx = ready(&mut inner, uploading);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());
        assert!(b_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Guest]);
    }

    #[test]
    fn lend_after_zero_lends_as_soon_as_the_share_is_free() {
        let (mut inner, now) = fair(2);
        inner.lend_after = Duration::ZERO;
        inner.last_guest_done = Some(now);
        let a = inner.try_reserve(Role::Owner).unwrap();
        let _a_rx = ready(&mut inner, a);
        let b = inner.try_reserve(Role::Owner).unwrap();
        let mut b_rx = ready(&mut inner, b);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(b_rx.try_recv().is_ok());
    }

    #[test]
    fn fair_mode_ignores_idle_hold_and_an_owner_upload() {
        let (mut inner, now) = fair(2);
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());
        release_any(&mut inner, Role::Owner, now);

        let _uploading = inner.try_reserve(Role::Owner).unwrap();
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(
            inner.pump(now + Duration::from_secs(1)),
            Pump::Idle
        ));
        assert!(guest_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Guest]);
    }

    #[test]
    fn switching_to_fair_cancels_nothing_and_the_next_free_slot_goes_to_the_guest() {
        let (mut inner, now) = scheduler_with(2, 4);
        inner.owner_limit = 4;
        let a = inner.try_reserve(Role::Owner).unwrap();
        let mut a_rx = ready(&mut inner, a);
        let b = inner.try_reserve(Role::Owner).unwrap();
        let mut b_rx = ready(&mut inner, b);
        inner.pump(now);
        assert!(a_rx.try_recv().is_ok());
        assert!(b_rx.try_recv().is_ok());

        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert_eq!(inner.set_mode(Mode::Fair), Ok(Mode::Priority));
        inner.pump(now);
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Owner]);

        release_any(&mut inner, Role::Owner, now);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());
        assert!(owner_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Guest]);
    }

    #[test]
    fn switching_back_to_priority_lets_the_owner_take_the_free_slot() {
        let (mut inner, now) = fair(2);
        inner.last_guest_done = Some(now);
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        inner.pump(now);
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_err());

        assert_eq!(inner.set_mode(Mode::Priority), Ok(Mode::Fair));
        inner.pump(now);
        assert!(second_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Owner, Role::Owner]);
    }

    #[test]
    fn fair_mode_with_three_slots_gives_the_owner_two() {
        let (mut inner, now) = fair(3);
        let mut receivers = Vec::new();
        for _ in 0..3 {
            let id = inner.try_reserve(Role::Owner).unwrap();
            receivers.push(ready(&mut inner, id));
        }
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        inner.pump(now);
        let granted = receivers
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted, 2);
        assert!(guest_rx.try_recv().is_ok());
    }

    #[test]
    fn a_lend_delay_too_long_to_represent_never_lends_and_does_not_panic() {
        let (mut inner, now) = fair(2);
        inner.lend_after = Duration::MAX;
        inner.last_guest_done = Some(now);
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        assert!(matches!(
            inner.pump(now + Duration::from_secs(3600)),
            Pump::Idle
        ));
        assert!(first_rx.try_recv().is_ok());
        assert!(second_rx.try_recv().is_err());
    }

    #[test]
    fn an_idle_hold_too_long_to_represent_never_ends_and_does_not_panic() {
        let (mut inner, now) = scheduler();
        inner.idle_hold = Duration::MAX;
        inner.last_owner_done = Some(now);
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(
            inner.pump(now + Duration::from_secs(3600)),
            Pump::Idle
        ));
        assert!(guest_rx.try_recv().is_err());
    }

    #[test]
    fn fair_mode_waits_lend_after_from_the_guests_latest_start() {
        // Four slots: guest share is two, owner share is two. A single guest
        // has just started, so its unused second slot is not lent to the owner
        // until `lend_after` has elapsed.
        let (mut inner, now) = fair(4);
        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        inner.pump(now);
        assert!(guest_rx.try_recv().is_ok());

        let mut owners = Vec::new();
        for _ in 0..4 {
            let id = inner.try_reserve(Role::Owner).unwrap();
            owners.push(ready(&mut inner, id));
        }
        match inner.pump(now + Duration::from_secs(1)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(4)),
            Pump::Idle => panic!("expected a timer for the loan"),
        }
        let granted = |rxs: &mut Vec<oneshot::Receiver<()>>| {
            rxs.iter_mut().filter_map(|rx| rx.try_recv().ok()).count()
        };
        assert_eq!(granted(&mut owners), 2, "only the owner share at first");
        inner.pump(now + Duration::from_secs(5));
        assert_eq!(
            granted(&mut owners),
            1,
            "the guest's quiet second slot is lent to the owner"
        );
        assert_eq!(
            roles(&inner),
            vec![Role::Guest, Role::Owner, Role::Owner, Role::Owner]
        );
    }

    #[test]
    fn priority_mode_blocks_guests_while_owner_is_running_on_startup() {
        // Startup: last_owner_done == None, 4 slots, 1 owner actively running.
        // Guests must NOT be admitted into slots 2..4 while the owner runs.
        let (mut inner, now) = scheduler_with(4, 4);
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(owner_rx.try_recv().is_ok());
        assert_eq!(inner.last_owner_done, None);

        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(guest_rx.try_recv().is_err());
        assert!(matches!(
            inner.pump(now + Duration::from_secs(120)),
            Pump::Idle
        ));
        assert!(guest_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner]);
    }

    #[test]
    fn priority_mode_blocks_guests_during_long_owner_prefill_past_idle_hold() {
        let (mut inner, now) = scheduler_with(4, 4);
        // Owner #1 finishes at t=0, setting last_owner_done = Some(0).
        let first = inner.try_reserve(Role::Owner).unwrap();
        let mut first_rx = ready(&mut inner, first);
        inner.pump(now);
        assert!(first_rx.try_recv().is_ok());
        release_any(&mut inner, Role::Owner, now);

        // Owner #2 starts at t=10s and stays in-flight past t=55s (> 45s after t=0).
        let t10 = now + Duration::from_secs(10);
        let second = inner.try_reserve(Role::Owner).unwrap();
        let mut second_rx = ready(&mut inner, second);
        inner.pump(t10);
        assert!(second_rx.try_recv().is_ok());

        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        // At t=60s (60s after last_owner_done, 50s into owner #2's prefill),
        // guest must still be blocked because an owner is actively running.
        let t60 = now + Duration::from_secs(60);
        assert!(matches!(inner.pump(t60), Pump::Idle));
        assert!(guest_rx.try_recv().is_err());
        assert_eq!(roles(&inner), vec![Role::Owner]);

        // Owner #2 finishes at t=100s; idle_hold now runs from t=100s to t=145s.
        let t100 = now + Duration::from_secs(100);
        release_any(&mut inner, Role::Owner, t100);
        match inner.pump(t100 + Duration::from_secs(10)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(35)),
            Pump::Idle => panic!("expected idle_hold sleep after owner finished"),
        }
        assert!(guest_rx.try_recv().is_err());

        assert!(matches!(
            inner.pump(t100 + Duration::from_secs(45)),
            Pump::Idle
        ));
        assert!(guest_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Guest]);
    }

    #[test]
    fn fair_mode_does_not_strip_slots_from_an_actively_running_owner() {
        let (mut inner, now) = scheduler_with(8, 16);
        inner.owner_limit = 16;
        inner.set_mode(Mode::Fair).unwrap();

        // Owner runs 1 long request (e.g., 72s prefill).
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(owner_rx.try_recv().is_ok());

        // 8 guests arrive.
        let mut guests = Vec::new();
        for _ in 0..8 {
            let id = inner.try_reserve(Role::Guest).unwrap();
            guests.push(ready(&mut inner, id));
        }

        // Even 60s into the owner's request (well past lend_after = 5s), guests
        // get only their own 4 fair-share slots, never the owner's 3 unused slots.
        assert!(matches!(
            inner.pump(now + Duration::from_secs(60)),
            Pump::Idle
        ));
        let mut granted_count = guests
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted_count, 4);
        assert_eq!(inner.running(Role::Owner), 1);
        assert_eq!(inner.running(Role::Guest), 4);

        // Once the owner finishes at t=72s, lend_after runs from t=72s.
        let t72 = now + Duration::from_secs(72);
        release_any(&mut inner, Role::Owner, t72);
        match inner.pump(t72 + Duration::from_secs(1)) {
            Pump::Sleep(left) => assert_eq!(left, Duration::from_secs(4)),
            Pump::Idle => panic!("expected lend_after timer after owner finished"),
        }
        assert_eq!(inner.running(Role::Guest), 4);

        // At t=77s (5s after owner finished), guests borrow 3 slots (total 7),
        // still leaving min_owner_reserve = 1 slot free for a returning owner.
        assert!(matches!(
            inner.pump(t72 + Duration::from_secs(5)),
            Pump::Idle
        ));
        granted_count += guests
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted_count, 7);
        assert_eq!(inner.running(Role::Guest), 7);
    }

    #[test]
    fn fair_mode_min_owner_reserve_keeps_slot_free_for_returning_owner() {
        let (mut inner, now) = scheduler_with(8, 16);
        inner.owner_limit = 16;
        inner.set_mode(Mode::Fair).unwrap();
        assert_eq!(inner.min_owner_reserve, 1);

        // Owner finished 10s ago (past lend_after = 5s).
        inner.last_owner_done = Some(now);
        let t10 = now + Duration::from_secs(10);

        let mut guests = Vec::new();
        for _ in 0..8 {
            let id = inner.try_reserve(Role::Guest).unwrap();
            guests.push(ready(&mut inner, id));
        }
        assert!(matches!(inner.pump(t10), Pump::Idle));
        let granted = guests
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted, 7, "guests capped at parallelism - min_owner_reserve");
        assert_eq!(inner.running(Role::Guest), 7);

        // Returning owner gets the reserved 8th slot immediately with 0ms wait.
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        assert!(matches!(inner.pump(t10), Pump::Idle));
        assert!(owner_rx.try_recv().is_ok());
        assert_eq!(inner.running(Role::Owner), 1);
        assert_eq!(inner.running(Role::Guest), 7);
    }

    #[test]
    fn fair_mode_min_owner_reserve_clamps_to_owner_share_and_protects_guest_share() {
        let (mut inner, now) = scheduler_with(4, 8);
        inner.owner_limit = 8;
        inner.set_mode(Mode::Fair).unwrap();
        // Reserve larger than owner's share (2) must not eat into guest's share (2).
        inner.min_owner_reserve = 10;

        let mut guests = Vec::new();
        for _ in 0..4 {
            let id = inner.try_reserve(Role::Guest).unwrap();
            guests.push(ready(&mut inner, id));
        }
        assert!(matches!(inner.pump(now), Pump::Idle));
        let granted = guests
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted, 2, "guests always receive their full fair share");
        assert_eq!(inner.running(Role::Guest), 2);
    }

    #[test]
    fn fair_mode_two_slots_default_reserve_keeps_owner_slot_free() {
        let (mut inner, now) = fair(2);
        assert_eq!(inner.min_owner_reserve, 1);
        inner.last_owner_done = Some(now);
        let a = inner.try_reserve(Role::Guest).unwrap();
        let mut a_rx = ready(&mut inner, a);
        let b = inner.try_reserve(Role::Guest).unwrap();
        let mut b_rx = ready(&mut inner, b);

        assert!(matches!(
            inner.pump(now + Duration::from_secs(60)),
            Pump::Idle
        ));
        assert!(a_rx.try_recv().is_ok());
        assert!(b_rx.try_recv().is_err());

        let owner = inner.try_reserve(Role::Owner).unwrap();
        let mut owner_rx = ready(&mut inner, owner);
        assert!(matches!(
            inner.pump(now + Duration::from_secs(60)),
            Pump::Idle
        ));
        assert!(owner_rx.try_recv().is_ok());
        assert_eq!(roles(&inner), vec![Role::Guest, Role::Owner]);
    }

    #[test]
    fn fair_mode_slow_guest_upload_reserves_only_one_slot() {
        let (mut inner, now) = scheduler_with(8, 16);
        inner.owner_limit = 16;
        inner.set_mode(Mode::Fair).unwrap();

        // 1 guest slowly uploading (EntryState::Reading).
        let slow_guest = inner.try_reserve(Role::Guest).unwrap();

        // 8 owners are ready.
        let mut owners = Vec::new();
        for _ in 0..8 {
            let id = inner.try_reserve(Role::Owner).unwrap();
            owners.push(ready(&mut inner, id));
        }

        // Owner gets its 4 slots + borrows 3 of the 4 guest slots = 7 total.
        // Exactly 1 slot stays reserved for the 1 slow-uploading guest.
        assert!(matches!(inner.pump(now), Pump::Idle));
        let granted = owners
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted, 7);
        assert_eq!(inner.running(Role::Owner), 7);

        // When the slow guest finishes uploading, it takes the reserved 8th slot.
        let mut guest_rx = ready(&mut inner, slow_guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(guest_rx.try_recv().is_ok());
        assert_eq!(inner.running(Role::Guest), 1);
        assert_eq!(inner.running(Role::Owner), 7);
    }

    #[test]
    fn fair_mode_slow_owner_uploads_reserve_exact_count_above_min_reserve() {
        let (mut inner, now) = scheduler_with(8, 16);
        inner.owner_limit = 16;
        inner.set_mode(Mode::Fair).unwrap();
        assert_eq!(inner.min_owner_reserve, 1);

        // 2 owners slowly uploading (EntryState::Reading).
        let _owner1 = inner.try_reserve(Role::Owner).unwrap();
        let _owner2 = inner.try_reserve(Role::Owner).unwrap();

        let mut guests = Vec::new();
        for _ in 0..8 {
            let id = inner.try_reserve(Role::Guest).unwrap();
            guests.push(ready(&mut inner, id));
        }

        // Guests get 4 (own share) + 2 borrowed = 6, reserving 2 for the 2 uploads.
        assert!(matches!(inner.pump(now), Pump::Idle));
        let granted = guests
            .iter_mut()
            .filter_map(|rx| rx.try_recv().ok())
            .count();
        assert_eq!(granted, 6);
        assert_eq!(inner.running(Role::Guest), 6);
    }

    #[test]
    fn set_parallelism_shrinks_gracefully_and_clamps_zero_to_one() {
        let (mut inner, now) = scheduler_with(4, 8);
        inner.owner_limit = 8;
        inner.set_mode(Mode::Fair).unwrap();

        // Fill all 4 slots (2 owner, 2 guest).
        let mut rxs = Vec::new();
        for role in [Role::Owner, Role::Owner, Role::Guest, Role::Guest] {
            let id = inner.try_reserve(role).unwrap();
            rxs.push(ready(&mut inner, id));
        }
        inner.pump(now);
        assert_eq!(inner.inflight.len(), 4);

        // Shrink cap to 2 while 4 are in flight: none are dropped, waiter stays queued.
        assert_eq!(inner.set_parallelism(2), 4);
        assert_eq!(inner.slots, 2);
        assert_eq!(inner.mode, Mode::Fair);
        let waiter = inner.try_reserve(Role::Owner).unwrap();
        let mut waiter_rx = ready(&mut inner, waiter);
        inner.pump(now);
        assert_eq!(inner.inflight.len(), 4);
        assert!(waiter_rx.try_recv().is_err());

        // Releasing 2 drops inflight to 2 (still == cap), so waiter still waits.
        release_any(&mut inner, Role::Guest, now);
        release_any(&mut inner, Role::Guest, now);
        inner.pump(now);
        assert!(waiter_rx.try_recv().is_err());

        // Releasing 1 more drops inflight to 1 (< 2). Because the guests just
        // finished at `now` and the owner already holds its 1 fair-share slot,
        // the waiting owner waits `lend_after` (5s) before borrowing the guest slot.
        release_any(&mut inner, Role::Owner, now);
        assert!(matches!(inner.pump(now), Pump::Sleep(d) if d == Duration::from_secs(5)));
        assert!(waiter_rx.try_recv().is_err());

        inner.pump(now + Duration::from_secs(5));
        assert!(waiter_rx.try_recv().is_ok());
        assert_eq!(inner.inflight.len(), 2);

        // Shrinking to 0 clamps to 1 and falls back Fair -> Priority.
        assert_eq!(inner.set_parallelism(0), 2);
        assert_eq!(inner.slots, 1);
        assert_eq!(inner.mode, Mode::Priority);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_set_parallelism_wakes_pump_and_dispatches_immediately() {
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_secs(45),
            Duration::from_secs(5),
            1,
            Mode::Priority,
        );
        scheduler.spawn_pump();
        let watch = crate::net::ConnWatch::new();

        let p1 = scheduler
            .try_reserve(Role::Owner)
            .unwrap()
            .admit(&watch)
            .await
            .unwrap();
        let r2 = scheduler.try_reserve(Role::Owner).unwrap();
        let r3 = scheduler.try_reserve(Role::Owner).unwrap();
        let mut a2 = Box::pin(r2.admit(&watch));
        let mut a3 = Box::pin(r3.admit(&watch));

        // Both wait because parallelism == 1.
        assert!(tokio::time::timeout(Duration::from_millis(30), &mut a2)
            .await
            .is_err());
        assert!(tokio::time::timeout(Duration::from_millis(30), &mut a3)
            .await
            .is_err());

        // Raising parallelism to 3 wakes pump_loop and admits both immediately.
        assert_eq!(scheduler.set_parallelism(3), 1);
        assert_eq!(scheduler.parallelism(), 3);
        let p2 = tokio::time::timeout(Duration::from_secs(2), a2)
            .await
            .expect("second owner was not dispatched after set_parallelism(3)")
            .unwrap();
        let p3 = tokio::time::timeout(Duration::from_secs(2), a3)
            .await
            .expect("third owner was not dispatched after set_parallelism(3)")
            .unwrap();

        let snap = scheduler.snapshot();
        assert_eq!(snap.parallelism, 3);
        assert_eq!(snap.owner_queue_limit, 4);
        assert_eq!(snap.guest_queue_limit, 4);
        assert_eq!(snap.inflight_owner, 3);
        assert_eq!(scheduler.mode(), Mode::Priority);
        drop((p1, p2, p3));
    }

    #[test]
    fn lightweight_getters_and_with_min_owner_reserve_work() {
        let scheduler = Scheduler::new(
            16,
            8,
            Duration::from_secs(45),
            Duration::from_secs(5),
            8,
            Mode::Fair,
        )
        .with_min_owner_reserve(2);
        assert_eq!(scheduler.mode(), Mode::Fair);
        assert_eq!(scheduler.parallelism(), 8);
        assert_eq!(scheduler.min_owner_reserve(), 2);
        assert_eq!(scheduler.set_min_owner_reserve(3), 2);
        assert_eq!(scheduler.min_owner_reserve(), 3);
        let snap = scheduler.snapshot();
        assert_eq!(snap.mode, Mode::Fair);
        assert_eq!(snap.parallelism, 8);
        assert_eq!(snap.owner_queue_limit, 16);
        assert_eq!(snap.guest_queue_limit, 8);
    }

    #[test]
    fn a_slot_given_back_unused_does_not_restart_the_idle_hold() {
        let (mut inner, now) = scheduler();
        let owner = inner.try_reserve(Role::Owner).unwrap();
        let _owner_rx = ready(&mut inner, owner);
        inner.pump(now);
        assert!(inner.release(owner, now, false));
        assert_eq!(inner.last_owner_done, None);

        let guest = inner.try_reserve(Role::Guest).unwrap();
        let mut guest_rx = ready(&mut inner, guest);
        assert!(matches!(inner.pump(now), Pump::Idle));
        assert!(
            guest_rx.try_recv().is_ok(),
            "no idle hold for a request that never ran"
        );
    }

    #[test]
    fn fair_mode_is_refused_with_one_slot() {
        let (mut inner, _) = scheduler();
        assert_eq!(inner.set_mode(Mode::Fair), Err(NeedsTwoSlots));
        assert_eq!(inner.mode, Mode::Priority);
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_secs(1),
            Duration::from_secs(5),
            1,
            Mode::Priority,
        );
        assert_eq!(scheduler.set_mode(Mode::Fair), Err(NeedsTwoSlots));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_fair_mode_admits_a_guest_beside_a_running_owner() {
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_secs(60),
            Duration::from_secs(5),
            2,
            Mode::Priority,
        );
        scheduler.spawn_pump();
        let watch = crate::net::ConnWatch::new();

        let owner = scheduler.try_reserve(Role::Owner).unwrap();
        let _running = owner.admit(&watch).await.unwrap();
        assert_eq!(scheduler.set_mode(Mode::Fair), Ok(Mode::Priority));
        assert_eq!(scheduler.snapshot().mode, Mode::Fair);

        let guest = scheduler.try_reserve(Role::Guest).unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(2), guest.admit(&watch))
            .await
            .expect("guest waited out idle_hold in fair mode")
            .unwrap();
        assert_eq!(permit.role(), Role::Guest);
    }

    #[test]
    fn a_grant_nobody_picked_up_is_given_back_when_the_reservation_drops() {
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_secs(45),
            Duration::from_secs(5),
            2,
            Mode::Fair,
        );
        let reservation = scheduler.try_reserve(Role::Guest).unwrap();
        let (tx, rx) = oneshot::channel();
        assert!(scheduler.lock().mark_ready(reservation.id, tx));
        scheduler.lock().pump(Instant::now());
        assert_eq!(scheduler.snapshot().inflight_guest, 1);

        drop(reservation);
        drop(rx);
        let snapshot = scheduler.snapshot();
        assert_eq!(snapshot.inflight_guest, 0);
        assert_eq!(snapshot.guest_waiting, 0);
    }

    #[tokio::test]
    async fn a_request_dropped_right_after_its_grant_frees_the_slot() {
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_secs(45),
            Duration::from_secs(5),
            2,
            Mode::Fair,
        );
        let watch = crate::net::ConnWatch::new();
        let reservation = scheduler.try_reserve(Role::Guest).unwrap();
        let mut admit = Box::pin(reservation.admit(&watch));
        // One poll: the request is now waiting for its grant.
        assert!(tokio::time::timeout(Duration::ZERO, &mut admit)
            .await
            .is_err());
        assert_eq!(scheduler.snapshot().guest_waiting, 1);

        // The slot comes free and is granted, but the request is dropped
        // (its client left) before it is polled again.
        scheduler.lock().pump(Instant::now());
        assert_eq!(scheduler.snapshot().inflight_guest, 1);
        drop(admit);

        let snapshot = scheduler.snapshot();
        assert_eq!(snapshot.inflight_guest, 0, "the granted slot leaked");
        assert_eq!(snapshot.guest_waiting, 0);

        let next = scheduler.try_reserve(Role::Guest).unwrap();
        scheduler.spawn_pump();
        let permit = tokio::time::timeout(Duration::from_secs(2), next.admit(&watch))
            .await
            .expect("the next guest request was not admitted")
            .unwrap();
        assert_eq!(permit.role(), Role::Guest);
    }

    #[test]
    fn snapshot_reports_in_flight_ages_oldest_first() {
        let (mut inner, now) = fair(2);
        let a = inner.try_reserve(Role::Guest).unwrap();
        let _a_rx = ready(&mut inner, a);
        inner.pump(now);
        let b = inner.try_reserve(Role::Owner).unwrap();
        let _b_rx = ready(&mut inner, b);
        inner.pump(now + Duration::from_secs(30));
        let snapshot = inner.snapshot(now + Duration::from_secs(90));
        assert_eq!(
            snapshot.inflight_ages,
            vec![
                (Role::Guest, Duration::from_secs(90)),
                (Role::Owner, Duration::from_secs(60))
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_idle_hold_waits_before_admitting_a_guest() {
        let scheduler = Scheduler::new(
            4,
            4,
            Duration::from_millis(150),
            Duration::from_secs(5),
            1,
            Mode::Priority,
        );
        scheduler.spawn_pump();
        let watch = crate::net::ConnWatch::new();

        let owner = scheduler.try_reserve(Role::Owner).unwrap();
        let permit = owner.admit(&watch).await.unwrap();
        assert_eq!(permit.role(), Role::Owner);
        drop(permit);

        let guest = scheduler.try_reserve(Role::Guest).unwrap();
        let started = Instant::now();
        let permit = tokio::time::timeout(Duration::from_secs(2), guest.admit(&watch))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(permit.role(), Role::Guest);
        assert!(started.elapsed() >= Duration::from_millis(140));
    }
}
