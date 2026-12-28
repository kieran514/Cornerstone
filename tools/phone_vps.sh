#!/bin/bash
# Starts the GPU side of the phone page (vps/phone_server.py) in the background, on this PC's private network address.
cd "$(dirname "$0")/.."; systemctl --user is-active -q cornerstone-vps && { echo "already running"; exit; }
systemd-run --user --unit cornerstone-vps -p WorkingDirectory="$PWD" -E PYTHONPATH=.:tools ${PY:-$HOME/anaconda3/envs/mapanything/bin/python} -W ignore vps/phone_server.py ${MAP:-out/birmingham_mended/vps_s2} "$(tailscale ip -4)" 8140 ${KEEP:-/media/$USER/SSDNEW/Autocompass/phone}
