# Buoy: away from home

Your devices can use the swarm when they're out of the house: chat with the model on your phone
from work, or point a coding tool on your laptop at it from a café. The swarm stays at home; only
your requests and the replies travel. (Devices away from home never run parts of the model:
every word would have to cross the internet.)

Clamor calls this **Buoy**. It is **off until the swarm's owner switches it on**.

## Switching it on

**Coordinator → Buoy · away from home → Buoy: use the swarm away from home** (the owner only).

- Devices connected at that moment are told how to reach home right away. A device that is not
  connected learns it the next time it's home, so **each device must have been home once** after
  this is switched on.
- **Which devices:** every device of the swarm may use it, unless an admin switches it off for that
  device in the same card ("Only at home"). Switching a device off closes its connection at once.
  Removing a device from the swarm does too.
- The card shows which devices are connected from away right now, and whether directly or through
  the relay.
- Each device says whether it **knows the way home** (it has been told the current relay) or
  **needs to be home once** to learn it.
- **Check** dials home the way a device away from home would (through the relay only) and says
  whether it got through. On a device, the same check is in **Settings → Buoy · away from home**:
  try it at home before you leave. It can't prove that a direct connection will work from
  outside (that depends on the network you're on), but the relay is what devices fall back on.
- If the coordinator can't reach the relay, the card says so (devices away from home can then
  only connect directly) and Clamor keeps trying.

## What works away from home

In the app on your phone or computer, everything works as at home. While it is away, a small
buoy sits on the **Swarm** tab, and the Swarm screen says how it is connected.

**Leaving and coming home** needs nothing from you. Away from home, the device keeps trying the
home network every few seconds; back on your Wi-Fi it switches to it within about ten seconds (on
Android, as soon as the phone joins the Wi-Fi). If it seems slow, **Try home network now** (on
the Swarm screen, and in Settings → Buoy · away from home) tries at once. Don't switch Buoy off
for this: the switch on the Coordinator screen is for everyone in the swarm.

**Private chats** work too, more slowly. At home, your device and the devices running the middle
of the model pass numbers straight to each other. Away from home they can't reach each other, so
the coordinator passes them along, still encrypted between your device and theirs: the coordinator
can't read them, the same as at home. Every word crosses the internet twice, so replies come
slower. Your device needs its part of the model, which it gets the first time you use private
chats **at home** and then keeps.

Apps on a computer that joined the swarm (coding tools, scripts) keep using
`http://127.0.0.1:7421` on that computer: it is the swarm's dashboard and API on that device, and
it follows the device wherever it goes.

A browser on a device that never joined the swarm can't connect from away. Use the app.

## How devices reach home

Most homes can't be reached from the internet: the router (often two routers, yours and your
internet provider's) only lets connections out. Clamor uses [iroh](https://www.iroh.computer/),
a connection library, to get through anyway:

1. **Directly** when it can: both ends reach out to each other at the same moment ("hole
   punching"), which usually works even behind two routers.
2. **Through a relay** when a network doesn't allow that (often mobile data). The relay passes the
   encrypted traffic along.

### The relay

The relay is used only when devices can't connect directly. It **can't read anything**: the
connection is encrypted end to end between your device and the coordinator. It **does see**:

- which devices connect (their keys, which mean nothing outside your swarm), and when;
- how much they send;
- their internet addresses.

Choose under **Coordinator → Buoy · away from home → (relay)**:

| Relay | What it means |
|---|---|
| **Public** (the default) | Free relays run by n0, the company that makes iroh. No account. Clamor picks the one closest to home when Buoy is switched on, and keeps it. |
| **Your own** | A relay you run ([iroh-relay](https://crates.io/crates/iroh-relay)) on a machine with a public internet address and a certificate, such as a small cloud server. Nobody else is involved. |
| **None** | Direct connections only. Most private, but devices on networks that block them can't reach home. With no relay, the coordinator's UDP port (7425, `--buoy-port`) has to be reachable: forwarded on your router, or over a VPN. |

Changing the relay tells connected devices at once; a device away from home at that moment can't
reach home until it has been home once.

## Security

- **Only devices that joined at home get in.** The coordinator's identity for Buoy is
  its swarm key, which every device pinned when it joined. A device's identity is its own swarm key,
  which the coordinator approved. Right after the encrypted handshake, the coordinator closes any
  connection from a key it hasn't approved (or that is kept at home), before Clamor reads anything
  from it. A stranger also needs the coordinator's key just to try.
- **Each request is still signed** by the device, as on the encrypted dashboard at home, and must be
  signed by the same device the connection belongs to. Requests from away never count as "the
  coordinator machine itself", which at home means the owner.
- **Nothing is opened on your router.** Clamor doesn't use UPnP (the part of iroh that does is
  not built in), and doesn't publish your devices' addresses to any lookup service: a device
  learns how to reach home while it's at home.
- **What changes when it is on:** the coordinator can be reached from the internet at all, by
  devices of the swarm. That is the point of it, and the reason it is off by default.
- **iroh is younger than WireGuard.** WireGuard (the VPN protocol behind Tailscale) is older and
  more widely audited. iroh uses QUIC with TLS 1.3, standard and well-studied building blocks, and
  is used in production by several projects, but has had less scrutiny. If you already run
  Tailscale or another VPN, Clamor also works over it, by the coordinator's VPN address, with
  Buoy off.

## Not yet

- Joining a new device from away (devices join at home).
- `clamor-node relay` (running your own relay with Clamor itself); use iroh-relay for now.
