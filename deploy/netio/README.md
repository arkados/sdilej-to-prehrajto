# NETIO deployment

The production pipeline runs as two systemd instances on NETIO. The preparation
instance verifies sources, and the continuous instance transfers one video at a
time. Both keep their existing GitHub checkpoints on `main`.

Provision the `sdilej-sync` system user with home
`/var/lib/sdilej-to-prehrajto`. Give it a repository-scoped GitHub deploy key
with write access and a GitHub host key verified against the GitHub Meta API.
Create two clones of the production `main` branch as that user under the home
directory, named `prepare` and `continuous`. Configure a checkpoint commit
identity in each clone. Install the project and its `whisper` extra in
`/opt/sdilej-to-prehrajto/venv` and install FFmpeg on the host.

Install `run` in `/opt/sdilej-to-prehrajto` and the template unit in
`/etc/systemd/system`. Copy the example environment to
`/etc/sdilej-to-prehrajto/runtime.env` and load production credentials there.
Keep the GitHub repository variable `CONTINUOUS_ENABLED` set to `false` and
stop the existing hosted production runs before enabling the
`sdilej-to-prehrajto@prepare` and `sdilej-to-prehrajto@continuous` services.
Pause the NETIO uploader before running a manual GitHub pilot upload to the
same target account.
