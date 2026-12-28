#!/bin/bash
# The iPhone app from Linux, with xtool and the iOS SDK out of Xcode.xip (xtool sdk install Xcode_27.1.xip; Swift 6.4).
# app.sh login     sign in to Apple yourself (once)
# app.sh           build, sign and install on the iPhone on the USB cable
B=${IOSBUILD:-${CORNERSTONE_DATA:-..}/iosbuild}; export PATH="$B/swift/usr/bin:$B/bin:$PATH"; cd "$(dirname "$0")/../ios" || exit 1
case "$1" in login) xtool auth login --mode password ;; "") xtool dev run --usb ;; *) xtool "$@" ;; esac
