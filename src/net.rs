//! Socket flags and a disconnect watch that does not read bytes off the connection.
//!
//! While a request is queued or waiting for a long prefill, hyper is not reading
//! the client socket, so a client that has gone away would otherwise keep its
//! queue or GPU slot. The watch registers a duplicate of the client socket on a
//! single shared Linux `epoll` instance watching only `EPOLLRDHUP | EPOLLHUP |
//! EPOLLERR | EPOLLET | EPOLLONESHOT` (never `EPOLLIN` or `EPOLLOUT`). It never
//! calls `read` or `recv`, so it cannot consume a pipelined byte or request body,
//! causes zero idle wakeups, and detects disconnects in sub-millisecond time.

use std::collections::HashMap;
use std::io;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::task::{Context, Poll, Waker};

use tokio::net::TcpStream;
use tokio::sync::Notify;

#[derive(Debug)]
pub struct ConnWatch {
    closed: AtomicBool,
    waker: Mutex<Option<Waker>>,
    closed_notify: Notify,
    /// A duplicate of the client socket, so the connection can be cut from
    /// outside hyper (a write hyper is blocked on then fails at once) and
    /// queried via `TCP_INFO` for `bytes_acked`. Shared via `Arc` with
    /// `PeerWatchGuard` when armed through `arm_shared` / `arm_and_watch`.
    client: Mutex<Option<Arc<std::net::TcpStream>>>,
}

impl ConnWatch {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            closed: AtomicBool::new(false),
            waker: Mutex::new(None),
            closed_notify: Notify::new(),
            client: Mutex::new(None),
        })
    }

    /// Share one duplicate of the client socket between `ConnWatch` and
    /// `PeerWatchGuard`, keeping per-connection client fds at 2 instead of 3.
    pub fn arm_shared(&self, client: Arc<std::net::TcpStream>) {
        *self.client.lock().unwrap_or_else(|err| err.into_inner()) = Some(client);
    }

    /// Bytes of response the client's TCP stack has acknowledged so far, or
    /// `None` when unknown. It stops growing once the client stops reading (its
    /// receive window closes), however large the send buffers are.
    pub fn bytes_acked(&self) -> Option<u64> {
        let client = self.client.lock().unwrap_or_else(|err| err.into_inner());
        let fd = client.as_ref()?.as_raw_fd();
        // SAFETY: tcp_info is plain old data; getsockopt writes at most `len`
        // bytes into it and reports how many it wrote.
        unsafe {
            let mut info: libc::tcp_info = std::mem::zeroed();
            let mut len = std::mem::size_of::<libc::tcp_info>() as libc::socklen_t;
            let rc = libc::getsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_INFO,
                (&mut info as *mut libc::tcp_info).cast(),
                &mut len,
            );
            let needed =
                std::mem::offset_of!(libc::tcp_info, tcpi_bytes_acked) + std::mem::size_of::<u64>();
            (rc == 0 && len as usize >= needed).then_some(info.tcpi_bytes_acked)
        }
    }

    /// Shut the client connection down in both directions and mark it closed.
    /// Used when a client stops reading: hyper is then blocked writing and
    /// would never drop the response body (and the slot it holds) otherwise.
    pub fn cut(&self) {
        if let Some(client) = self
            .client
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take()
        {
            let _ = client.shutdown(std::net::Shutdown::Both);
        }
        self.close();
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Some(waker) = self
            .waker
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take()
        {
            waker.wake();
        }
        self.closed_notify.notify_waiters();
    }

    /// Lock-free fast-path check for whether the connection has closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Wait until this connection is marked closed. Safe for multiple concurrent
    /// waiters and does not clobber the single-slot `poll_closed` waker.
    pub async fn until_closed(&self) {
        if self.is_closed() {
            return;
        }
        let notified = self.closed_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_closed() {
            return;
        }
        notified.await;
    }

    /// Lock-free fast-path check, then register the task waker (skipping clone
    /// when `will_wake` already matches) and re-check the flag under the lock so
    /// a concurrent `close()` cannot leave the waiter asleep.
    pub fn poll_closed(&self, cx: &mut Context<'_>) -> Poll<()> {
        if self.is_closed() {
            return Poll::Ready(());
        }
        let mut slot = self.waker.lock().unwrap_or_else(|err| err.into_inner());
        if self.is_closed() {
            return Poll::Ready(());
        }
        if !slot.as_ref().is_some_and(|w| w.will_wake(cx.waker())) {
            *slot = Some(cx.waker().clone());
        }
        Poll::Pending
    }
}

/// Duplicate a Tokio `TcpStream` into a nonblocking `std::net::TcpStream`
/// (`F_DUPFD_CLOEXEC`) without deregistering and re-registering the Tokio
/// stream on the mio epoll reactor.
pub fn dup_stream(stream: &TcpStream) -> io::Result<std::net::TcpStream> {
    let owned = stream.as_fd().try_clone_to_owned()?;
    Ok(std::net::TcpStream::from(owned))
}

pub fn prepare_accepted(stream: TcpStream) -> io::Result<(TcpStream, std::net::TcpStream)> {
    stream.set_nodelay(true)?;
    set_keepalive(stream.as_raw_fd())?;
    let monitor = dup_stream(&stream)?;
    Ok((stream, monitor))
}

pub(crate) fn set_keepalive(fd: RawFd) -> io::Result<()> {
    // 60s idle, then three 10s probes. A vanished peer stops holding the GPU slot
    // after about 90s even if it never sends a FIN.
    unsafe {
        let yes: libc::c_int = 1;
        if libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            &yes as *const _ as *const libc::c_void,
            std::mem::size_of_val(&yes) as libc::socklen_t,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        let idle: libc::c_int = 60;
        let interval: libc::c_int = 10;
        let count: libc::c_int = 3;
        if libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_KEEPIDLE,
            &idle as *const _ as *const libc::c_void,
            std::mem::size_of_val(&idle) as libc::socklen_t,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        if libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_KEEPINTVL,
            &interval as *const _ as *const libc::c_void,
            std::mem::size_of_val(&interval) as libc::socklen_t,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        if libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_KEEPCNT,
            &count as *const _ as *const libc::c_void,
            std::mem::size_of_val(&count) as libc::socklen_t,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub fn peer_hung_up(fd: RawFd) -> bool {
    let mut pollfd = libc::pollfd {
        fd,
        events: libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pollfd, 1, 0) };
    if rc < 0 {
        return false;
    }
    let hit = libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
    pollfd.revents & hit != 0
}

/// Shared Linux `epoll` instance watching all active client monitor fds for
/// `EPOLLRDHUP | EPOLLHUP | EPOLLERR | EPOLLET | EPOLLONESHOT` (never `EPOLLIN`).
#[derive(Debug)]
struct PeerReactor {
    epfd: OwnedFd,
    next_id: AtomicU64,
    entries: Mutex<HashMap<u64, Weak<ConnWatch>>>,
}

static PEER_REACTOR: OnceLock<Arc<PeerReactor>> = OnceLock::new();
static PEER_REACTOR_INIT: Mutex<()> = Mutex::new(());

impl PeerReactor {
    fn global() -> io::Result<&'static Arc<Self>> {
        if let Some(reactor) = PEER_REACTOR.get() {
            return Ok(reactor);
        }
        let _guard = PEER_REACTOR_INIT
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if let Some(reactor) = PEER_REACTOR.get() {
            return Ok(reactor);
        }
        let reactor = Self::start()?;
        let _ = PEER_REACTOR.set(reactor);
        Ok(PEER_REACTOR.get().expect("peer reactor initialized"))
    }

    fn start() -> io::Result<Arc<Self>> {
        let epfd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if epfd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `epfd` is a freshly created valid fd owned exclusively by us.
        let epfd = unsafe { OwnedFd::from_raw_fd(epfd) };
        let reactor = Arc::new(Self {
            epfd,
            next_id: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
        });
        let thread_reactor = Arc::clone(&reactor);
        std::thread::Builder::new()
            .name("peer-watch".into())
            .spawn(move || thread_reactor.run_loop())?;
        Ok(reactor)
    }

    fn run_loop(self: Arc<Self>) {
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 64];
        loop {
            let n = unsafe {
                libc::epoll_wait(
                    self.epfd.as_raw_fd(),
                    events.as_mut_ptr(),
                    events.len() as libc::c_int,
                    -1,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
            if n == 0 {
                continue;
            }
            let mut to_close = Vec::with_capacity(n as usize);
            {
                let mut entries = self.entries.lock().unwrap_or_else(|err| err.into_inner());
                for ev in &events[..n as usize] {
                    let id = ev.u64;
                    if let Some(weak) = entries.remove(&id) {
                        if let Some(watch) = weak.upgrade() {
                            to_close.push(watch);
                        }
                    }
                }
            }
            for watch in to_close {
                watch.close();
            }
        }
    }

    fn register(
        reactor: &'static Arc<Self>,
        monitor: Arc<std::net::TcpStream>,
        watch: Arc<ConnWatch>,
        skip_precheck: bool,
    ) -> io::Result<PeerWatchGuard> {
        if watch.is_closed() {
            return Ok(PeerWatchGuard { active: None });
        }
        let fd = monitor.as_raw_fd();
        if !skip_precheck && peer_hung_up(fd) {
            watch.close();
            return Ok(PeerWatchGuard { active: None });
        }
        let id = reactor.next_id.fetch_add(1, Ordering::Relaxed);
        reactor
            .entries
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .insert(id, Arc::downgrade(&watch));

        let mut ev = libc::epoll_event {
            events: (libc::EPOLLRDHUP
                | libc::EPOLLHUP
                | libc::EPOLLERR
                | libc::EPOLLET
                | libc::EPOLLONESHOT) as u32,
            u64: id,
        };
        let rc = unsafe {
            libc::epoll_ctl(
                reactor.epfd.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                fd,
                &mut ev,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            reactor
                .entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            return Err(err);
        }
        Ok(PeerWatchGuard {
            active: Some(ActivePeerWatch {
                reactor,
                id,
                monitor,
            }),
        })
    }
}

/// RAII guard for a client socket registered with the shared `epoll` peer
/// watcher. Dropping it deregisters the fd via `EPOLL_CTL_DEL` **before**
/// releasing its `Arc<std::net::TcpStream>`, preventing kernel `epitem` leaks
/// across dup'd open file descriptions and fd-reuse races.
#[derive(Debug)]
pub struct PeerWatchGuard {
    active: Option<ActivePeerWatch>,
}

#[derive(Debug)]
struct ActivePeerWatch {
    reactor: &'static Arc<PeerReactor>,
    id: u64,
    monitor: Arc<std::net::TcpStream>,
}

impl Drop for PeerWatchGuard {
    fn drop(&mut self) {
        if let Some(active) = self.active.take() {
            // SAFETY: `active.monitor` is still alive here so its fd refers to
            // the exact open file description registered in `epoll`.
            unsafe {
                let _ = libc::epoll_ctl(
                    active.reactor.epfd.as_raw_fd(),
                    libc::EPOLL_CTL_DEL,
                    active.monitor.as_raw_fd(),
                    std::ptr::null_mut(),
                );
            }
            active
                .reactor
                .entries
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .remove(&active.id);
        }
    }
}

/// Register a shared duplicate of the client socket with the shared Linux
/// `epoll` peer-disconnect watcher. Hold the returned `PeerWatchGuard` for the
/// lifetime of the connection (no spawned task required).
pub fn watch_peer_shared(
    monitor: Arc<std::net::TcpStream>,
    watch: Arc<ConnWatch>,
) -> io::Result<PeerWatchGuard> {
    let reactor = PeerReactor::global()?;
    PeerReactor::register(reactor, monitor, watch, false)
}

/// Arm `watch` with `monitor` (sharing one `Arc<std::net::TcpStream>` so each
/// client connection uses 2 fds instead of 3) and register it on the shared
/// `epoll` peer watcher.
pub fn arm_and_watch(
    watch: &Arc<ConnWatch>,
    monitor: std::net::TcpStream,
) -> io::Result<PeerWatchGuard> {
    let monitor = Arc::new(monitor);
    watch.arm_shared(Arc::clone(&monitor));
    watch_peer_shared(monitor, Arc::clone(watch))
}

/// Event-driven async peer disconnect watch (backwards-compatible entry point,
/// retained for unit tests). Uses the shared Linux `epoll` reactor with zero
/// polling and zero idle wakeups; falls back to polling only if `epoll`
/// registration fails.
#[cfg(test)]
pub async fn watch_peer(monitor: std::net::TcpStream, flag: Arc<ConnWatch>) {
    let monitor = Arc::new(monitor);
    match watch_peer_shared(Arc::clone(&monitor), Arc::clone(&flag)) {
        Ok(_guard) => {
            flag.until_closed().await;
        }
        Err(_) => {
            let fd = monitor.as_raw_fd();
            loop {
                if flag.is_closed() || peer_hung_up(fd) {
                    flag.close();
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::task::{RawWaker, RawWakerVTable};
    use std::time::{Duration, Instant};
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    struct CountingWaker {
        clones: AtomicUsize,
        wakes: AtomicUsize,
    }

    impl CountingWaker {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                clones: AtomicUsize::new(0),
                wakes: AtomicUsize::new(0),
            })
        }

        fn into_waker(self: &Arc<Self>) -> Waker {
            let ptr = Arc::into_raw(Arc::clone(self)) as *const ();
            // SAFETY: vtable upholds RawWaker clone/wake/drop contracts via Arc.
            unsafe { Waker::from_raw(RawWaker::new(ptr, &COUNTING_VTABLE)) }
        }
    }

    static COUNTING_VTABLE: RawWakerVTable = RawWakerVTable::new(
        |ptr| {
            let arc = unsafe { Arc::from_raw(ptr as *const CountingWaker) };
            arc.clones.fetch_add(1, Ordering::Relaxed);
            let cloned = Arc::clone(&arc);
            let _ = Arc::into_raw(arc);
            RawWaker::new(Arc::into_raw(cloned) as *const (), &COUNTING_VTABLE)
        },
        |ptr| {
            let arc = unsafe { Arc::from_raw(ptr as *const CountingWaker) };
            arc.wakes.fetch_add(1, Ordering::Relaxed);
        },
        |ptr| {
            let arc = unsafe { Arc::from_raw(ptr as *const CountingWaker) };
            arc.wakes.fetch_add(1, Ordering::Relaxed);
            let _ = Arc::into_raw(arc);
        },
        |ptr| {
            let _ = unsafe { Arc::from_raw(ptr as *const CountingWaker) };
        },
    );

    async fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (client, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
        (accepted.unwrap().0, client.unwrap())
    }

    #[tokio::test]
    async fn sub_50ms_disconnect_detection_without_reads() {
        let (server, mut client) = loopback_pair().await;
        let (_server, monitor) = prepare_accepted(server).unwrap();
        let watch = ConnWatch::new();
        let _guard = arm_and_watch(&watch, monitor).unwrap();

        assert!(!watch.is_closed());
        assert!(watch.bytes_acked().is_some());

        // Sending data while server does NOT read must NOT trigger a false close
        // (verifies EPOLLIN is not registered on the peer watcher).
        client.write_all(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n").await.unwrap();
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(!watch.is_closed(), "incoming data must not trigger disconnect");

        // Now close the peer socket while server still performs zero reads.
        let started = Instant::now();
        drop(client);
        tokio::time::timeout(Duration::from_millis(50), watch.until_closed())
            .await
            .expect("peer disconnect must be detected in < 50ms");
        let elapsed = started.elapsed();
        assert!(watch.is_closed());
        assert!(
            elapsed < Duration::from_millis(50),
            "disconnect detection took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn watch_peer_async_detects_disconnect_in_sub_50ms() {
        let (server, client) = loopback_pair().await;
        let (_server, monitor) = prepare_accepted(server).unwrap();
        let watch = ConnWatch::new();
        let task = tokio::spawn(watch_peer(monitor, Arc::clone(&watch)));

        // Give the spawned task a moment to register.
        tokio::task::yield_now().await;
        assert!(!watch.is_closed());

        let started = Instant::now();
        drop(client);
        tokio::time::timeout(Duration::from_millis(50), watch.until_closed())
            .await
            .expect("watch_peer must detect disconnect in < 50ms");
        assert!(started.elapsed() < Duration::from_millis(50));
        // watch_peer itself should also exit cleanly without needing abort().
        tokio::time::timeout(Duration::from_millis(50), task)
            .await
            .expect("watch_peer task should exit promptly")
            .unwrap();
    }

    #[tokio::test]
    async fn epoll_catches_already_closed_socket_even_without_precheck() {
        let (server, client) = loopback_pair().await;
        let (_server, monitor) = prepare_accepted(server).unwrap();
        drop(client);
        // Wait briefly so the kernel processes the loopback FIN before EPOLL_CTL_ADD.
        tokio::time::sleep(Duration::from_millis(5)).await;

        let watch = ConnWatch::new();
        let reactor = PeerReactor::global().unwrap();
        let _guard = PeerReactor::register(reactor, Arc::new(monitor), Arc::clone(&watch), true)
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), watch.until_closed())
            .await
            .expect("EPOLL_CTL_ADD must report already-hung-up peer immediately");
        assert!(watch.is_closed());
    }

    #[test]
    fn is_closed_fast_path_and_will_wake_safety() {
        let watch = ConnWatch::new();
        let w1_state = CountingWaker::new();
        let w1 = w1_state.into_waker();
        let mut cx1 = Context::from_waker(&w1);

        // First poll registers w1 (1 clone). Subsequent 99 polls with the same
        // waker must see `will_wake() == true` and perform 0 additional clones.
        for _ in 0..100 {
            assert!(watch.poll_closed(&mut cx1).is_pending());
        }
        assert_eq!(w1_state.clones.load(Ordering::Relaxed), 1);
        assert!(!watch.is_closed());

        // Polling with a different waker replaces w1 and clones w2 once.
        let w2_state = CountingWaker::new();
        let w2 = w2_state.into_waker();
        let mut cx2 = Context::from_waker(&w2);
        assert!(watch.poll_closed(&mut cx2).is_pending());
        assert!(watch.poll_closed(&mut cx2).is_pending());
        assert_eq!(w2_state.clones.load(Ordering::Relaxed), 1);

        // Closing wakes w2 (not w1) and switches fast-path `is_closed()` to true.
        watch.close();
        assert!(watch.is_closed());
        assert_eq!(w1_state.wakes.load(Ordering::Relaxed), 0);
        assert_eq!(w2_state.wakes.load(Ordering::Relaxed), 1);

        // Once closed, `poll_closed` hits the lock-free fast path without cloning.
        let w3_state = CountingWaker::new();
        let w3 = w3_state.into_waker();
        let mut cx3 = Context::from_waker(&w3);
        for _ in 0..100 {
            assert!(watch.poll_closed(&mut cx3).is_ready());
        }
        assert_eq!(w3_state.clones.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn concurrent_until_closed_and_poll_closed_both_wake() {
        let watch = ConnWatch::new();
        let w_state = CountingWaker::new();
        let waker = w_state.into_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(watch.poll_closed(&mut cx).is_pending());

        let watch2 = Arc::clone(&watch);
        let waiter = tokio::spawn(async move {
            watch2.until_closed().await;
        });
        tokio::task::yield_now().await;

        watch.close();
        assert_eq!(w_state.wakes.load(Ordering::Relaxed), 1);
        tokio::time::timeout(Duration::from_millis(50), waiter)
            .await
            .expect("until_closed waiter must wake even when poll_closed is registered")
            .unwrap();
    }

    #[tokio::test]
    async fn clean_fd_and_drop_lifecycle() {
        let reactor = PeerReactor::global().unwrap();
        let mut seen_ids = Vec::with_capacity(120);

        for i in 0..120 {
            let (server, client) = loopback_pair().await;
            let (server, monitor) = prepare_accepted(server).unwrap();
            assert_ne!(
                server.as_raw_fd(),
                monitor.as_raw_fd(),
                "monitor must be a distinct dup fd"
            );
            let monitor = Arc::new(monitor);
            let weak_monitor = Arc::downgrade(&monitor);
            let watch = ConnWatch::new();
            watch.arm_shared(Arc::clone(&monitor));
            let guard = watch_peer_shared(Arc::clone(&monitor), Arc::clone(&watch)).unwrap();
            let reg_id = guard
                .active
                .as_ref()
                .expect("live peer must register on epoll reactor")
                .id;
            seen_ids.push(reg_id);
            assert!(
                reactor.entries.lock().unwrap().contains_key(&reg_id),
                "reactor entry {reg_id} missing right after registration"
            );
            drop(monitor);

            // Only `watch` and `guard` hold `monitor` (2 fds total for server+monitor).
            assert_eq!(weak_monitor.strong_count(), 2);

            match i % 3 {
                0 => {
                    // Peer disconnects first.
                    drop(client);
                    tokio::time::timeout(Duration::from_millis(50), watch.until_closed())
                        .await
                        .unwrap();
                }
                1 => {
                    // Server cuts stalled client (`cut` drops watch's Arc, guard still holds 1).
                    watch.cut();
                    assert!(watch.is_closed());
                    assert_eq!(weak_monitor.strong_count(), 1);
                    assert!(watch.bytes_acked().is_none());
                }
                _ => {
                    // Normal completion without peer disconnect.
                    watch.close();
                }
            }
            drop(guard);
            drop(watch);
            drop(server);

            // Prove `monitor` was actually dropped (closing its OwnedFd) and its
            // reactor table entry was removed immediately on drop.
            assert!(
                weak_monitor.upgrade().is_none(),
                "monitor Arc leaked on iteration {i}"
            );
            assert!(
                !reactor.entries.lock().unwrap().contains_key(&reg_id),
                "reactor entry {reg_id} leaked on iteration {i}"
            );
        }

        // Confirm none of the 120 registrations remain in the shared reactor table.
        let entries = reactor.entries.lock().unwrap();
        for id in seen_ids {
            assert!(!entries.contains_key(&id), "reactor entry {id} still present");
        }
    }
}
