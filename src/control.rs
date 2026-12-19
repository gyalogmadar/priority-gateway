//! The control token. `POST /gateway/mode` and `POST /gateway/parallelism` need
//! it in `X-Gateway-Token`, so only a process of the user running the gateway,
//! which can read the 0600 file in its 0700 runtime directory, can change live
//! scheduler settings. Loopback TCP carries no peer credential: without the
//! token, any local account (a system daemon, a container with host networking)
//! could alter the gateway. The token is new on every start;
//! `scripts/gateway-mode` and `scripts/gateway-parallelism` read it each time.

use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::PathBuf;

pub const HEADER: &str = "x-gateway-token";

/// `$XDG_RUNTIME_DIR/priority-gateway/control-token`.
pub fn token_path() -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")?;
    Some(
        PathBuf::from(dir)
            .join("priority-gateway")
            .join("control-token"),
    )
}

/// Make a fresh token and write it, readable by this user only.
pub fn create() -> Result<(String, PathBuf), String> {
    let path = token_path().ok_or("XDG_RUNTIME_DIR is not set")?;
    let dir = path.parent().ok_or("bad token path")?;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|err| format!("{}: {err}", dir.display()))?;
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut random| random.read_exact(&mut bytes))
        .map_err(|err| format!("/dev/urandom: {err}"))?;
    let token: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    let tmp = dir.join(format!(".control-token.{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let write = || -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)?;
        file.write_all(token.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp, &path)
    };
    write().map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {err}", path.display())
    })?;
    Ok((token, path))
}

/// Whether `given` is the token, without an early exit on the first mismatch.
pub fn matches(expected: &str, given: &[u8]) -> bool {
    expected.len() == given.len()
        && expected
            .bytes()
            .zip(given)
            .fold(0u8, |diff, (a, b)| diff | (a ^ b))
            == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_match() {
        assert!(matches("abc", b"abc"));
        assert!(!matches("abc", b"abd"));
        assert!(!matches("abc", b"ab"));
        assert!(!matches("abc", b""));
    }
}
