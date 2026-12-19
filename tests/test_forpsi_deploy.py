from configparser import ConfigParser
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "forpsi"


def _service():
    parser = ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str
    parser.read(DEPLOY / "sdilej-to-prehrajto@.service")
    return parser["Service"]


def test_shared_forpsi_host_runs_the_pipeline_unprivileged_and_behind_the_films_uploaders():
    service = _service()
    assert service["User"] == "uploaders"
    assert service["Group"] == "uploaders"
    assert int(service["Nice"]) > 0
    assert int(service["CPUWeight"]) < 100


def test_git_uses_the_deploy_key_of_the_service_home():
    service = _service()
    command = next(line for line in (DEPLOY / "sdilej-to-prehrajto@.service").read_text().splitlines()
                   if line.startswith('Environment="GIT_SSH_COMMAND='))
    assert "-i /var/lib/sdilej-to-prehrajto/.ssh/id_ed25519" in command
    assert "StrictHostKeyChecking=yes" in command
    assert "HOME=/var/lib/sdilej-to-prehrajto" in service["Environment"] or \
        "Environment=HOME=/var/lib/sdilej-to-prehrajto" in (DEPLOY / "sdilej-to-prehrajto@.service").read_text()


def test_forpsi_preparation_keeps_a_deep_lane_beside_the_fast_lane():
    # With one preparation worker the deep lane gets no worker, and every film
    # parked as source_deep_scan_needed waits forever (thousands after the move
    # from GitHub Actions, which ran three workers).
    import re

    from sdilej_to_prehrajto.cli import deep_prepare_worker_count

    run = (DEPLOY / "run").read_text()
    default = int(re.search(r'--prepare-workers "\$\{PREPARE_WORKERS:-(\d+)\}"', run).group(1))
    example = int(re.search(r"^PREPARE_WORKERS=(\d+)$",
                            (DEPLOY / "runtime.env.example").read_text(), re.M).group(1))
    for workers in (default, example):
        deep = deep_prepare_worker_count(workers)
        assert deep >= 1
        assert workers - deep >= 1
    assert 'GITHUB_RUN_ID="forpsi-' in run


def _run_continuous(tmp_path, cli_outputs):
    """Run deploy/forpsi/run continuous with a fake Python, Git and sleep."""
    import os
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = tmp_path / "run"
    script.write_text(
        (DEPLOY / "run").read_text().replace("/opt/sdilej-to-prehrajto/venv/bin/python", str(bin_dir / "python"))
    )
    script.chmod(0o755)
    passes = tmp_path / "passes"
    passes.mkdir()
    for index, (status, text) in enumerate(cli_outputs):
        (passes / f"{index}.out").write_text(text)
        (passes / f"{index}.status").write_text(str(status))
    sleeps = tmp_path / "sleeps"
    (bin_dir / "python").write_text(
        "#!/bin/bash\n"
        '[ "$2" = sdilej_to_prehrajto.migration ] && exit 0\n'
        f'n=$(ls {passes}/*.done 2>/dev/null | wc -l)\n'
        f'[ -f {passes}/$n.out ] || exit 99\n'
        f'touch {passes}/$n.done; cat {passes}/$n.out; exit $(cat {passes}/$n.status)\n'
    )
    (bin_dir / "git").write_text("#!/bin/bash\nexit 0\n")
    (bin_dir / "sleep").write_text(
        f'#!/bin/bash\necho "$1" >> {sleeps}\n'
        f'[ $(wc -l < {sleeps}) -ge {len(cli_outputs)} ] && kill -TERM $PPID\nexit 0\n'
    )
    for name in ("python", "git", "sleep"):
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "INVOCATION_ID": "test"}
    for name in ("CONTINUOUS_IDLE_SECONDS", "CONTINUOUS_FAILURE_SECONDS"):
        env.pop(name, None)
    subprocess.run([str(script), "continuous"], cwd=tmp_path, env=env, timeout=30, check=False)
    return [int(line) for line in sleeps.read_text().split()]


def test_idle_and_failed_continuous_passes_do_not_retry_the_sdilej_login_quickly(tmp_path):
    idle = "transfer_plan=1 pending_target_checks=1 new_transfer_candidates=0 old_target_checks=1\n"
    busy = "planned=5 plan_sha=abc\n"
    delays = _run_continuous(
        tmp_path,
        [(0, idle), (0, "planned=0 plan_sha=abc\n"), (1, "http_failure status=429\n"), (0, busy)],
    )
    assert delays[0] >= 600
    assert delays[1] >= 600
    assert delays[2] >= 1800
    assert delays[3] <= 30


def test_saved_source_sessions_live_in_the_writable_state_directory():
    service = (DEPLOY / "sdilej-to-prehrajto@.service").read_text()
    assert "Environment=SDILEJ_SESSION_DIR=/var/lib/sdilej-to-prehrajto/sessions" in service
    assert "StateDirectory=sdilej-to-prehrajto" in service
    example = (DEPLOY / "runtime.env.example").read_text()
    assert all(f"SDILEJ_{slot}_EMAIL=" in example for slot in (1, 2, 3))
    assert "SDILEJ_SESSION_KEY=" in example
