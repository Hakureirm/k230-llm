#!/usr/bin/env python3
"""Drive the K230 serial console non-interactively from the Mac.

Usage:  python3 scripts/k230_serial.py "shell command to run on the board"
Env:    K230_PORT (default: auto-detect /dev/cu.usbserial* etc.)
        K230_TIMEOUT (per-command seconds, default 60)

It logs in as root (no password) if a login prompt is present, then runs the
command, using a split marker so the echoed command line can't be mistaken for
the completion marker. Prints the raw console transcript (good enough to read).
"""
import os, sys, time, termios, select, glob

def find_port():
    for pat in ("/dev/cu.usbserial*", "/dev/cu.wchusbserial*",
                "/dev/cu.SLAB_USBtoUART*", "/dev/cu.usbmodem*"):
        g = sorted(glob.glob(pat))
        if g:
            return g[0]
    return None

PORT = os.environ.get("K230_PORT") or find_port()
PASS = os.environ.get("K230_PASS", "")   # root password you set on the board; "" = no password

def open_port():
    fd = os.open(PORT, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
    a = termios.tcgetattr(fd)
    a[0] = 0; a[1] = 0; a[3] = 0                      # iflag/oflag/lflag = raw
    a[2] = termios.CREAD | termios.CLOCAL | termios.CS8
    a[4] = termios.B115200; a[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd

def w(fd, s): os.write(fd, s.encode())

def read_until(fd, markers, timeout):
    end = time.time() + timeout; buf = b""
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            try: d = os.read(fd, 4096)
            except OSError: d = b""
            if d:
                buf += d
                for m in markers:
                    if m.encode() in buf:
                        return m, buf
    return None, buf

def ensure_login(fd):
    w(fd, "\r")
    m, buf = read_until(fd, ["login:", "# ", "#", "$"], 3)
    if b"login:" in buf:
        w(fd, "root\r")
        m, buf = read_until(fd, ["assword", "# ", "#", "$"], 5)
        if b"assword" in buf:
            w(fd, PASS + "\r")
            read_until(fd, ["# ", "#", "$"], 5)

def run(fd, cmd, timeout):
    ts = int(time.time() * 1000) % 1000000
    mark = "K230_DO" + "NE_%d" % ts                  # what we wait for in OUTPUT
    sent = "K230_DO''NE_%d" % ts                     # echoed cmd won't contain mark
    w(fd, "%s ; echo %s\r" % (cmd, sent))
    m, buf = read_until(fd, [mark], timeout)
    return m, buf.decode("utf-8", "replace")

def main():
    if not PORT:
        print("NO_SERIAL_PORT_FOUND"); sys.exit(1)
    sys.stderr.write("PORT=%s\n" % PORT)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "true"
    timeout = int(os.environ.get("K230_TIMEOUT", "60"))
    fd = open_port()
    try:
        ensure_login(fd)
        m, out = run(fd, cmd, timeout)
        sys.stdout.write(out)
        if m is None:
            sys.stderr.write("\n[!] completion marker not seen within %ss\n" % timeout)
    finally:
        os.close(fd)

main()
