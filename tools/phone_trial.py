#!/usr/bin/env python3
"""Run a local Buddy inference trial with a shared lock and temperature log."""
import argparse
import csv
import fcntl
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def skin_sensor():
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            if (zone/'type').read_text().strip()=='skin-msm-therm':
                return zone/'temp'
        except OSError:
            continue
    raise RuntimeError('skin-msm-therm unavailable')

def degrees(path):
    value=float(path.read_text().strip())/1000
    if not math.isfinite(value) or not -20<=value<=100:
        raise ValueError('invalid skin sensor reading')
    return value

def run(command,lock,log,sensor,start,stop,interval=0.25):
    if not 0<start<stop or interval<=0:
        raise ValueError('expected positive start temperature below the stop temperature')
    with lock.open('a') as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('another phone trial holds the lock') from e
        initial=degrees(sensor)
        if initial>start:
            raise RuntimeError(f'skipped at {initial:.1f} C, start limit {start:.1f} C')
        # Never overwrite a previous measurement. Keep prompts out of this log.
        with log.open('x') as out:
            writer=csv.writer(out)
            writer.writerow(['unix_time','elapsed_seconds','skin_c'])
            begin=time.monotonic()
            def record(temp):
                writer.writerow([f'{time.time():.3f}',f'{time.monotonic()-begin:.3f}',f'{temp:.3f}'])
                out.flush()
            record(initial)
            with subprocess.Popen(command) as child:
                try:
                    while True:
                        try:
                            code=child.wait(timeout=interval)
                        except subprocess.TimeoutExpired:
                            code=None
                        temp=degrees(sensor)
                        record(temp)
                        if temp>=stop:
                            raise RuntimeError(f'trial reached {temp:.1f} C, discard timing')
                        if code is not None:
                            return code
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True,help='same local inode across benchmark clients')
    parser.add_argument('--log',type=Path,required=True,help='new CSV path')
    parser.add_argument('--start-c',type=float,default=41)
    parser.add_argument('--stop-c',type=float,default=46)
    parser.add_argument('--engine',type=Path,default=ROOT/'build/buddy-engine')
    parser.add_argument('args',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.args[:1]!=['--'] or len(args.args)<2:
        parser.error('pass -- followed by buddy-engine arguments')
    try:
        return run([args.engine,*args.args[1:]],args.lock,args.log,skin_sensor(),args.start_c,args.stop_c)
    except (OSError,ValueError,RuntimeError) as error:
        print(f'phone trial: {error}',file=sys.stderr)
        return 2

if __name__=='__main__':
    sys.exit(main())
