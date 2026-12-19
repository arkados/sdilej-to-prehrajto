# Forpsi deployment

Since 2026-12-19 the production pipeline runs on the Forpsi server `uploaders-2`
(194.182.92.113) as two systemd instances. The NETIO trial server it ran on
before was cancelled on that day. The preparation instance verifies sources and
the continuous instance transfers one video at a time. Both keep their GitHub
checkpoints on `main`, so a move only needs fresh clones of `main`.

The host also runs the films uploaders (Lenka Tůmová, the third FastShare
account and Markéta). The units therefore run as the existing unprivileged
`uploaders` user, with `Nice=10`, `CPUWeight=20` and two preparation workers
(`PREPARE_WORKERS`): one fast and one deep. With a single worker the deep lane
has no worker and films needing a deep review are never verified. Never run the pipeline or Git in its directories as root:
root-owned files stop the service from writing its checkpoints.

Setup, as root:

1. `install -d -o uploaders -g uploaders -m 0750 /var/lib/sdilej-to-prehrajto`
   and its `.ssh` directory (mode 0700). Generate an ed25519 key there as
   `uploaders`, register it as a write deploy key of this repository and write
   `known_hosts` from the `ssh_keys` of the GitHub Meta API.
2. As `uploaders`, clone `main` into `prepare` and `continuous` under
   `/var/lib/sdilej-to-prehrajto` (a local clone of the first one, with its
   `origin` set back to GitHub, avoids a second download) and set a checkpoint
   commit identity in each clone.
3. Create `/opt/sdilej-to-prehrajto/venv` and install the project dependencies
   with the `whisper` extra. FFmpeg comes from the host.
4. Install `run` in `/opt/sdilej-to-prehrajto`, the template unit in
   `/etc/systemd/system` and `runtime.env.example` as
   `/etc/sdilej-to-prehrajto/runtime.env` (root, 0600) with production
   credentials.
5. Keep the repository variable `CONTINUOUS_ENABLED` set to `false` so no hosted
   run competes with the server, then
   `systemctl enable --now sdilej-to-prehrajto@prepare sdilej-to-prehrajto@continuous`.

The Sdílej source rotates over the accounts in slots `SDILEJ_1_*` ..
`SDILEJ_N_*` (at least three). Each process (a continuous pass, the preparation
run and every extra worker) takes the next account from a shared cursor and
restores its encrypted session from `/var/lib/sdilej-to-prehrajto/sessions`
(`SDILEJ_SESSION_KEY`). It logs in only when that account has no valid saved
session. HTTP 429 pauses all accounts for at least 30 minutes. The journal shows
`sdilej_auth slot=N session=restored|created`; without slots the single
`SDILEJ_EMAIL` account logs in on every process start.

Each continuous pass still needs a source session. A pass without new work waits `CONTINUOUS_IDLE_SECONDS`
(900 s) and a failed pass, such as HTTP 429 on login, waits
`CONTINUOUS_FAILURE_SECONDS` (1800 s) instead of letting systemd restart it in
30 s. Do not lower these values on the shared host.

Pause the server uploader before running a manual GitHub pilot upload to the
same target account. The uploaders dashboard reads the unit state of
`sdilej-to-prehrajto@continuous` from this host.
