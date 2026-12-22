#!/usr/bin/env python3
"""
Compute the compose-hash for the chrono llm subnet CVMs on Phala Cloud.

Usage:
    python scripts/compute-compose-hash.py                    # validator (default)
    python scripts/compute-compose-hash.py --target self-test # self-test
    python scripts/compute-compose-hash.py --verify
"""

import argparse
import json
import os
import subprocess

from dstack_sdk import get_compose_hash

SCRIPT_DIR = os.path.dirname(__file__)
PRELAUNCH_PATH = os.path.join(SCRIPT_DIR, "prelaunch.sh")

TARGETS = {
    "validator": {
        "compose": os.path.join(SCRIPT_DIR, "..", "docker-compose.validator.yml"),
        "allowed_envs": ["HOTKEY_FILE_CONTENT", "OPENAI_API_KEY", "HF_TOKEN"],
    },
    "validator-cpu": {
        "compose": os.path.join(SCRIPT_DIR, "..", "docker-compose.validator.cpu.yml"),
        "allowed_envs": ["HOTKEY_FILE_CONTENT", "OPENAI_API_KEY", "HF_TOKEN"],
    },
    "self-test": {
        "compose": os.path.join(SCRIPT_DIR, "..", "docker-compose.self-test.yml"),
        "allowed_envs": ["HOTKEY_FILE_CONTENT", "HF_TOKEN", "HF_REPO"],
        "port_policy": {"ports": [{"port": 8090, "pp": False}], "restrict_mode": True},
    },
}

PHALA_DEFAULTS = {
    "runner": "docker-compose",
    "manifest_version": 2,
    "name": "",
    "kms_enabled": True,
    "local_key_provider_enabled": False,
    "no_instance_id": False,
    "public_logs": True,
    "public_sysinfo": True,
    "public_tcbinfo": True,
    "gateway_enabled": True,
    "tproxy_enabled": True,
    "features": ["kms", "tproxy-net"],
    "secure_time": False,
    "storage_fs": "zfs",
}


def compute_hash(target_name, target, storage_fs="zfs"):
    with open(target["compose"]) as f:
        docker_compose = f.read()

    with open(PRELAUNCH_PATH) as f:
        pre_launch_script = f.read()

    app_compose = dict(PHALA_DEFAULTS)
    app_compose["storage_fs"] = storage_fs
    app_compose["allowed_envs"] = target["allowed_envs"]
    app_compose["docker_compose_file"] = docker_compose
    app_compose["pre_launch_script"] = pre_launch_script
    if "port_policy" in target:
        app_compose["port_policy"] = target["port_policy"]

    h = get_compose_hash(app_compose)
    print(f"[{target_name}] compose-hash: {h}")
    return h


def main():
    parser = argparse.ArgumentParser(description="Compute Phala CVM compose-hash")
    parser.add_argument("--target", choices=list(TARGETS.keys()) + ["all"], default="all")
    parser.add_argument("--fs", choices=["zfs", "ext4"], default="zfs",
                        help="must match `phala deploy --fs` (default: zfs)")
    args = parser.parse_args()

    if args.target == "all":
        hashes = []
        for name, target in TARGETS.items():
            hashes.append(compute_hash(name, target, args.fs))
        print(f"\nALLOWED_COMPOSE_HASHES={','.join(hashes)}")
    else:
        h = compute_hash(args.target, TARGETS[args.target], args.fs)
        print(f"\nALLOWED_COMPOSE_HASHES={h}")


if __name__ == "__main__":
    main()
