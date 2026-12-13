//! Connection admission. Clients on this machine and remote peers draw from
//! separate pools, and no remote peer may hold more than its share of the remote
//! pool, so a guest that opens many connections can lock out neither the owner on
//! this machine nor the other peers.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

type PeerCounts = Arc<Mutex<HashMap<IpAddr, usize>>>;

pub struct ConnLimits {
    local: Arc<Semaphore>,
    remote: Arc<Semaphore>,
    per_peer: PeerCounts,
    per_peer_max: usize,
    pool: usize,
}

/// Held for the life of one connection.
pub struct ConnPermit {
    _slot: OwnedSemaphorePermit,
    peer: Option<(IpAddr, PeerCounts)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Every connection of the pool is open.
    Pool,
    /// This peer already holds its share of the remote pool.
    Peer,
}

impl Refused {
    pub fn as_str(self) -> &'static str {
        match self {
            Refused::Pool => "connection limit reached",
            Refused::Peer => "per-peer connection limit reached",
        }
    }
}

impl ConnLimits {
    /// `pool` connections for this machine and `pool` for remote peers, of which
    /// one peer may hold `per_peer_max`.
    pub fn new(pool: usize, per_peer_max: usize) -> Self {
        Self {
            local: Arc::new(Semaphore::new(pool)),
            remote: Arc::new(Semaphore::new(pool)),
            per_peer: Arc::new(Mutex::new(HashMap::new())),
            per_peer_max,
            pool,
        }
    }

    /// `ip` must already be normalized (no IPv4-mapped IPv6).
    pub fn admit(&self, ip: IpAddr, this_machine: bool) -> Result<ConnPermit, Refused> {
        if this_machine {
            let slot = self
                .local
                .clone()
                .try_acquire_owned()
                .map_err(|_| Refused::Pool)?;
            return Ok(ConnPermit {
                _slot: slot,
                peer: None,
            });
        }
        let mut counts = lock(&self.per_peer);
        let held = counts.get(&ip).copied().unwrap_or(0);
        if held >= self.per_peer_max {
            return Err(Refused::Peer);
        }
        let slot = self
            .remote
            .clone()
            .try_acquire_owned()
            .map_err(|_| Refused::Pool)?;
        *counts.entry(ip).or_insert(0) += 1;
        drop(counts);
        Ok(ConnPermit {
            _slot: slot,
            peer: Some((ip, Arc::clone(&self.per_peer))),
        })
    }

    /// Connections open now, in both pools.
    pub fn open(&self) -> usize {
        (2 * self.pool)
            .saturating_sub(self.local.available_permits())
            .saturating_sub(self.remote.available_permits())
    }
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        if let Some((ip, counts)) = self.peer.take() {
            let mut counts = lock(&counts);
            if let Some(held) = counts.get_mut(&ip) {
                *held = held.saturating_sub(1);
                if *held == 0 {
                    counts.remove(&ip);
                }
            }
        }
    }
}

fn lock(counts: &PeerCounts) -> std::sync::MutexGuard<'_, HashMap<IpAddr, usize>> {
    counts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    #[test]
    fn one_peer_cannot_take_the_whole_remote_pool() {
        let limits = ConnLimits::new(8, 3);
        let guest: Vec<_> = (0..3)
            .map(|_| limits.admit(ip("100.98.0.2"), false).unwrap())
            .collect();
        assert_eq!(
            limits.admit(ip("100.98.0.2"), false).err(),
            Some(Refused::Peer)
        );
        // Another peer and this machine still get in.
        let other = limits.admit(ip("100.98.0.3"), false).unwrap();
        let local = limits.admit(ip("127.0.0.1"), true).unwrap();
        assert_eq!(limits.open(), 5);
        drop(guest);
        assert_eq!(limits.open(), 2);
        // Closing gives the peer its share back.
        let again = limits.admit(ip("100.98.0.2"), false).unwrap();
        drop((other, local, again));
        assert_eq!(limits.open(), 0);
        assert!(lock(&limits.per_peer).is_empty());
    }

    #[test]
    fn this_machine_has_its_own_pool() {
        let limits = ConnLimits::new(4, 4);
        let remote: Vec<_> = (0..4)
            .map(|n| limits.admit(ip(&format!("100.64.0.{n}")), false).unwrap())
            .collect();
        assert_eq!(
            limits.admit(ip("100.64.0.9"), false).err(),
            Some(Refused::Pool)
        );
        let local: Vec<_> = (0..4)
            .map(|_| limits.admit(ip("127.0.0.1"), true).unwrap())
            .collect();
        assert_eq!(limits.admit(ip("::1"), true).err(), Some(Refused::Pool));
        drop((remote, local));
        assert_eq!(limits.open(), 0);
    }

    #[test]
    fn a_refused_peer_does_not_leak_a_count() {
        let limits = ConnLimits::new(1, 4);
        let held = limits.admit(ip("100.64.0.1"), false).unwrap();
        assert_eq!(
            limits.admit(ip("100.64.0.2"), false).err(),
            Some(Refused::Pool)
        );
        assert!(!lock(&limits.per_peer).contains_key(&ip("100.64.0.2")));
        drop(held);
        assert!(lock(&limits.per_peer).is_empty());
    }
}
