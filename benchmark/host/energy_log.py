"""Energy run, Pi side. Logs the Raspberry Pi 5's 3V3 rail current (PMIC ADC, vcgencmd pmic_read_adc 3V3_SYS_A) as fast as it can (~270 reads/s)
while the ESP32 runs its energy schedule powered from the Pi's 3.3 V header pin (USB unplugged). See rsa_bench.cpp (energy mode) for the schedule.
    python3 benchmark/host/energy_log.py --secs 420 --out results/raw/energy_trace.csv
Columns: t (s, wall clock), ma (rail current), mv (rail voltage, read once a second).
Run it first, then connect the wires: the trace has to include the rail with the ESP32 disconnected (the Pi's own draw) before and after.
In our run, plugging the 3.3 V jumper onto the powered pin left the ESP32's flash unreadable (boot loop, "invalid header", flat ~22 mA, no
8 s steps) until a full power cycle. What worked: wires on while the board was still on USB, then USB pulled (the board keeps running, no
reboot). The trace then has no power-up, and energy_measured.py places the board's clock with --anchor-trace (a trace that shows a reboot).
"""
import argparse, subprocess, time

p = argparse.ArgumentParser(); p.add_argument('--secs', type=float, default=420); p.add_argument('--out', required=True); args = p.parse_args()


def adc(name):
    o = subprocess.run(['vcgencmd', 'pmic_read_adc', name], capture_output=True, text=True).stdout
    return float(o.split('=')[1].strip().rstrip('AV'))


t0 = time.time(); mv = 1000 * adc('3V3_SYS_V'); last_v = t0; n = 0
with open(args.out, 'w') as fh:
    fh.write('t,ma,mv\n')
    while time.time() - t0 < args.secs:
        t = time.time(); ma = 1000 * adc('3V3_SYS_A')
        if t - last_v > 1: mv = 1000 * adc('3V3_SYS_V'); last_v = t
        fh.write('%.4f,%.3f,%.1f\n' % (t, ma, mv)); n += 1
        if n % 2700 == 0: print('%4.0f s  %6.1f mA' % (t - t0, ma), flush=True)
print('wrote %d samples to %s' % (n, args.out))
