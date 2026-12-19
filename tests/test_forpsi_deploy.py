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


def test_preparation_workers_default_to_one_on_the_shared_host():
    run = (DEPLOY / "run").read_text()
    assert '--prepare-workers "${PREPARE_WORKERS:-1}"' in run
    assert 'GITHUB_RUN_ID="forpsi-' in run
