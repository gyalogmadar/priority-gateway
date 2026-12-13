//! Listening sockets passed in by systemd socket activation.
//!
//! With a `.socket` unit, systemd owns the listening sockets and keeps them open
//! while this service restarts, so a client connecting mid-restart waits in the
//! kernel's accept queue instead of being refused. The protocol: `LISTEN_PID`
//! names this process, `LISTEN_FDS` counts the sockets, which start at fd 3.

use std::io;
use std::os::fd::{FromRawFd, RawFd};

use tokio::net::TcpListener;

const FIRST_FD: RawFd = 3;
const MAX_FDS: usize = 64;

/// The listeners systemd passed to this process, or `None` when it passed none.
pub fn from_systemd() -> io::Result<Option<Vec<TcpListener>>> {
    let pid = std::env::var("LISTEN_PID").ok();
    let fds = std::env::var("LISTEN_FDS").ok();
    let (Some(pid), Some(fds)) = (pid, fds) else {
        return Ok(None);
    };
    if pid.trim().parse::<u32>().ok() != Some(std::process::id()) {
        return Ok(None);
    }
    let count: usize = fds
        .trim()
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "LISTEN_FDS is not a number"))?;
    if count == 0 {
        return Ok(None);
    }
    if count > MAX_FDS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "LISTEN_FDS is implausibly large",
        ));
    }
    let mut listeners = Vec::with_capacity(count);
    for offset in 0..count {
        let fd = FIRST_FD + offset as RawFd;
        check_listening_tcp(fd)?;
        // SAFETY: systemd passed this descriptor to us for exactly this use; it is
        // a listening stream socket (checked above) and nothing else owns it.
        let listener = unsafe { std::net::TcpListener::from_raw_fd(fd) };
        set_cloexec(fd)?;
        listener.set_nonblocking(true)?;
        listeners.push(TcpListener::from_std(listener)?);
    }
    Ok(Some(listeners))
}

fn check_listening_tcp(fd: RawFd) -> io::Result<()> {
    let sock_type = getsockopt_int(fd, libc::SO_TYPE)?;
    let accepting = getsockopt_int(fd, libc::SO_ACCEPTCONN)?;
    if sock_type != libc::SOCK_STREAM || accepting != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("fd {fd} from systemd is not a listening stream socket"),
        ));
    }
    Ok(())
}

fn getsockopt_int(fd: RawFd, option: libc::c_int) -> io::Result<libc::c_int> {
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: value and len point to valid, correctly sized locals.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            option,
            (&mut value as *mut libc::c_int).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(value)
}

fn set_cloexec(fd: RawFd) -> io::Result<()> {
    // SAFETY: plain fcntl calls on a descriptor this process owns.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
