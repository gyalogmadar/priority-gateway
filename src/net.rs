//! Socket flags and a disconnect watch that does not read bytes off the connection.
//!
//! While a request is queued, hyper is not reading the socket, so a client that
//! has gone away would otherwise keep its queue slot. The watch polls the kernel
//! for hangup. It never calls `read` or `recv`, so it cannot consume a pipelined
//! byte or a request body.

use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use tokio::net::TcpStream;

#[derive(Debug)]
pub struct ConnWatch {
    closed: AtomicBool,
    waker: Mutex<Option<Waker>>,
    /// A duplicate of the client socket, so the connection can be cut from
    /// outside hyper (a write hyper is blocked on then fails at once).
    client: Mutex<Option<std::net::TcpStream>>,
}

impl ConnWatch {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            closed: AtomicBool::new(false),
            waker: Mutex::new(None),
            client: Mutex::new(None),
        })
    }

    /// Give the watch a duplicate of the client socket for `cut`.
    pub fn arm(&self, client: std::net::TcpStream) {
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
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub async fn until_closed(&self) {
        std::future::poll_fn(|cx| self.poll_closed(cx)).await;
    }

    /// Register the task waker before reading the flag so a close that lands in
    /// between cannot leave the waiter asleep.
    pub fn poll_closed(&self, cx: &mut Context<'_>) -> Poll<()> {
        *self.waker.lock().unwrap_or_else(|err| err.into_inner()) = Some(cx.waker().clone());
        if self.closed.load(Ordering::Acquire) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

pub fn prepare_accepted(stream: TcpStream) -> io::Result<(TcpStream, std::net::TcpStream)> {
    stream.set_nodelay(true)?;
    let std_stream = stream.into_std()?;
    std_stream.set_nonblocking(true)?;
    set_keepalive(std_stream.as_raw_fd())?;
    let monitor = std_stream.try_clone()?;
    let stream = TcpStream::from_std(std_stream)?;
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

pub async fn watch_peer(monitor: std::net::TcpStream, flag: Arc<ConnWatch>) {
    let fd = monitor.as_raw_fd();
    loop {
        if flag.is_closed() || peer_hung_up(fd) {
            flag.close();
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}
