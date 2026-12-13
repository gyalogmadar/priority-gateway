# priority-gateway

A priority proxy for a local inference server. It sits in front of the server and decides how the model's parallel slots are shared between an "owner" and "guests".

## Two modes

- **priority** (default) — the owner takes every free slot first; guests run once the owner has been idle for `idle_hold_secs`.
- **fair** — owner and guests each get half the slots; a side's slot is lent to the other once it has started a request and finished nothing for `lend_after_secs`. Running requests are never cut. Needs `parallelism >= 2`.

## Setup

Build:

```sh
cargo build --release
```

Configure `config.toml`:

```toml
# Where the gateway listens.
listen = ["127.0.0.1:8081"]
# The local inference server to proxy to (loopback, http://ip:port).
upstream = "http://127.0.0.1:8080"
# "priority" (default) or "fair".
mode = "priority"
```

Run:

```sh
./target/release/priority-gateway config.toml
```

## Owner vs guests

Peers are classified by their Tailscale identity. List the owner in `owner_logins` / `owner_node_names` and guests in `guest_node_names`; the gateway resolves each peer through the Tailscale local socket. With the default `tailnet_only = true`, only loopback and Tailscale peers are accepted.

## Switching modes

```sh
scripts/gateway-mode fair      # or priority / toggle
```

The switch is live (no restart, running requests untouched) and is written back to the config.

## systemd

`systemd/` ships a socket unit and drop-ins for running the gateway as a service.