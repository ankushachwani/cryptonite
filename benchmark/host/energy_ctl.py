"""Energy run, ESP32 side, over USB (run on the host the board is plugged into):
    python3 benchmark/host/energy_ctl.py dry     one round of the schedule over USB: per-phase times and the accelerator-vs-CPU check
    python3 benchmark/host/energy_ctl.py on      arm the energy mode: from the next power-up the board runs the schedule on its own
    python3 benchmark/host/energy_ctl.py report  disarm it and print the timeline the board saved during the run (writes --out)
    dry_models / on_models                       the same for schedule 1: every model, CPU on two cores vs filter on the accelerator + two cores
    dry_mfcc / on_mfcc                           schedule 2: the ten original int8 networks, one core / two cores / accelerator + CPU / accelerator path
    python3 benchmark/host/energy_ctl.py start --anchor results/raw/energy_models_anchor.txt
                                                 with the board armed, on USB and the 3.3 V wires both: reset it, note the wall-clock time of its
                                                 boot line (which carries its millis()), then wait for the USB cable to be pulled and note that time
The timeline lines are: E round=.. phase=.. start_ms=.. dur_ms=.. iters=.. per_us=.. ok=..
"""
import argparse, os, sys, time
import serial
p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'on', 'report', 'dry_models', 'on_models', 'dry_mfcc', 'on_mfcc', 'start']); p.add_argument('--port', default=os.environ.get('ESP32_PORT', '/dev/ttyUSB0'))
p.add_argument('--out', default=''); p.add_argument('--anchor', default=''); args = p.parse_args()
s = serial.Serial(args.port, 115200, timeout=1)
if args.cmd != 'report': s.dtr = False; s.rts = True; time.sleep(0.1); s.rts = False     # reset; not for 'report' (see below)


def lines(until, timeout):
    out, t0 = [], time.time()
    while time.time() - t0 < timeout:
        ln = s.readline().decode(errors='replace').strip()
        if not ln: continue
        print(ln, flush=True); out.append(ln)
        if ln.startswith(until): return out
    sys.exit('timed out waiting for ' + until)


if args.cmd == 'report':
    # no reset: in our run, after a reset the board did not answer ENERGY_OFF within 30 s (cause not found); without one it answered in 5 s.
    # It checks for input between phases, so this can take up to ~10 s. Then drain the replies to the extra ENERGY_OFFs before asking for the log.
    t0 = time.time(); got = False
    while time.time() - t0 < 30 and not got:
        s.write(b'ENERGY_OFF\n'); t1 = time.time()
        while time.time() - t1 < 0.7:
            ln = s.readline().decode(errors='replace').strip()
            if ln.startswith('ENERGY 0'): got = True; break
    if not got: sys.exit('board did not answer ENERGY_OFF')
    time.sleep(2); s.read(s.in_waiting or 1); s.reset_input_buffer(); s.write(b'ENERGY_REPORT\n')
    buf, t1 = b'', time.time()
    while time.time() - t1 < 6: buf += s.read(65536)
    ls = [l.strip() for l in buf.decode(errors='replace').splitlines() if l.strip().startswith('E ')]
    print('\n'.join(ls)); print('%d timeline lines' % len(ls))
    if args.out:
        with open(args.out, 'w') as fh: fh.write('\n'.join(ls) + '\n')
elif args.cmd == 'start':
    t_boot = ms = None; t0 = time.time()
    while time.time() - t0 < 20 and ms is None:
        ln = s.readline(); t = time.time(); ln = ln.decode(errors='replace').strip()
        if ln: print(ln, flush=True)
        if ln.startswith('ENERGY mode') and 'ms=' in ln: t_boot, ms = t, int(ln.split('ms=')[1])
    if ms is None: sys.exit('no ENERGY mode line: is the board armed (on / on_models)?')
    s.close(); print('board time 0 at %.3f; now pull the USB cable' % (t_boot - ms / 1e3), flush=True)
    while os.path.exists(args.port): time.sleep(0.05)
    t_usb = time.time(); print('USB pulled at %.3f (%.1f s after boot)' % (t_usb, t_usb - t_boot))
    with open(args.anchor, 'w') as fh: fh.write('board_zero_epoch=%.3f usb_out_epoch=%.3f\n' % (t_boot - ms / 1e3, t_usb))
else:
    lines('READY kws-bench', 15); time.sleep(1); s.reset_input_buffer()
    s.write({'dry': b'ENERGY_DRY\n', 'on': b'ENERGY_ON\n', 'dry_models': b'ENERGY_DRY_MODELS\n', 'on_models': b'ENERGY_ON_MODELS\n',
             'dry_mfcc': b'ENERGY_DRY_MFCC\n', 'on_mfcc': b'ENERGY_ON_MFCC\n'}[args.cmd])
    ls = lines('END', 900)
    if args.out:
        with open(args.out, 'w') as fh: fh.write('\n'.join(l for l in ls if l.startswith('E ')) + '\n')
