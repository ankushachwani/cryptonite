"""Serial driver for the benchmark firmware (runs on the host the ESP32 is plugged into)."""
import os, sys, time, struct
import serial

PORT = os.environ.get('ESP32_PORT', '/dev/ttyUSB0')

def crc16(b):
    c = 0xFFFF
    for x in b:
        c ^= x << 8
        for _ in range(8): c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c

class Board:
    def __init__(self, port=PORT, baud=115200, boot_timeout=15):
        self.s = serial.Serial(port, baud, timeout=1)
        self.reset(boot_timeout)

    def reset(self, timeout=15):
        s = self.s; s.dtr = False; s.rts = True; time.sleep(0.1); s.rts = False
        t0 = time.time()
        while time.time() - t0 < timeout:
            ln = s.readline().decode(errors='replace').strip()
            if ln.startswith('READY kws-bench'):
                quiet = time.time()                     # opening the port can reset the board a second time: wait for silence
                while time.time() - quiet < 1.5:
                    if s.readline(): quiet = time.time()
                s.reset_input_buffer(); return
        raise RuntimeError('board did not announce READY kws-bench')

    def send(self, line): self.s.write((line + '\n').encode()); self.s.flush()

    def lines_until(self, end='END', timeout=120):
        out = []; t0 = time.time()
        while time.time() - t0 < timeout:
            ln = self.s.readline().decode(errors='replace').strip()
            if not ln: continue
            if ln.startswith(end): return out
            if ln.startswith('ERR'): raise RuntimeError(ln)
            out.append(ln)
        raise TimeoutError('no %s after %ds; got %r' % (end, timeout, out[-3:]))

    def frame(self, payload: bytes):
        self.s.write(b'\xA5\x5A' + payload + struct.pack('>H', crc16(payload))); self.s.flush()

    def readline(self, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            ln = self.s.readline().decode(errors='replace').strip()
            if ln: return ln
        raise TimeoutError('serial read timeout')

    def info(self):
        self.send('INFO'); return self.lines_until('END', 10)

def kv(line):
    """'B key=s kernel=1 ...' -> dict of the key=value tokens (numbers converted)."""
    d = {}
    for tok in line.split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            try: d[k] = float(v) if ('.' in v or 'e' in v) else int(v)
            except ValueError: d[k] = v
    return d
