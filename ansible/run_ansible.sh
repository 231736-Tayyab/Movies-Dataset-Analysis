#!/usr/bin/env bash
# Runs the playbook from a throwaway Ansible control-node container that talks to the
# host Docker daemon. Works the same on the EC2 instance and on a laptop with Docker.
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock -v "$PWD:/ansible" -w /ansible \
  python:3.12-slim sh -c "pip install -q ansible-core==2.17.* docker 2>/dev/null && \
    ansible-galaxy collection install community.docker >/dev/null && \
    ANSIBLE_HOST_KEY_CHECKING=False ANSIBLE_FORCE_COLOR=1 ansible-playbook -i inventory.ini install_monitoring.yml"
