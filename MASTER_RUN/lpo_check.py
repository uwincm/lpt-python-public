#!/usr/bin/env python
"""
Check whether all of the LP object (LPO) files have been generated.

Usage: python lpo_check.py
(Run from the run directory, i.e., the same directory as lpt_run.py.)

Scans all LPO directories consistent with the settings below:
  {data_dir}/{label}/{filter}_{accum}h/thresh{thresh}/objects/
For each, the starting and ending times are the earliest and latest
objects_YYYYMMDDHH.nc files found. Every day in between is checked for
the expected files (one every data_time_interval hours), and each file must
be at least min_file_size bytes. Prints one line per day:
  YYYYMMDD: OK   or   YYYYMMDD: ERROR! x missing, y small
followed by a summary. Exit status is 1 if any issues were found.
"""
import datetime as dt
import glob
import os
import re
import sys

"""
Settings. Keep these consistent with lpt_run.py.
"""
dataset = {}
output = {}
dataset['data_time_interval'] = 3           # Time resolution of the data in hours.
output['data_dir'] = './data'
output['sub_directory_format'] = '%Y/%m/%Y%m%d'

min_file_size = 1024                        # Minimum LPO .nc file size (bytes).

################################################################################

FILE_RE = re.compile(r'^objects_(\d{10})\.nc$')


def find_lpo_times(objects_dir):
    """Return sorted list of datetimes for all objects_YYYYMMDDHH.nc files."""
    times = []
    for root, dirs, files in os.walk(objects_dir):
        for fn in files:
            m = FILE_RE.match(fn)
            if m:
                times.append(dt.datetime.strptime(m.group(1), '%Y%m%d%H'))
    return sorted(times)


def check_objects_dir(objects_dir, interval, sub_dir_fmt, min_size):
    """Check one LPO directory. Returns a dict with summary info."""
    print(f'Checking: {objects_dir}', flush=True)
    times = find_lpo_times(objects_dir)
    if len(times) == 0:
        print('  No LPO files found.')
        return None

    first, last = times[0], times[-1]
    day = dt.datetime(first.year, first.month, first.day)
    last_day = dt.datetime(last.year, last.month, last.day)

    ndays = nbad = tot_missing = tot_small = 0
    while day <= last_day:
        nmissing = nsmall = 0
        for hh in range(0, 24, interval):
            t = day + dt.timedelta(hours=hh)
            if t < first or t > last:
                continue
            fn = (objects_dir + '/' + t.strftime(sub_dir_fmt)
                  + t.strftime('/objects_%Y%m%d%H.nc'))
            if not os.path.isfile(fn):
                nmissing += 1
            elif os.path.getsize(fn) < min_size:
                nsmall += 1
        ymd = day.strftime('%Y%m%d')
        if nmissing == 0 and nsmall == 0:
            print(f'{ymd}: OK')
        else:
            print(f'{ymd}: ERROR! {nmissing} missing, {nsmall} small')
            nbad += 1
        ndays += 1
        tot_missing += nmissing
        tot_small += nsmall
        day += dt.timedelta(days=1)

    print(f'Starting time: {first:%Y%m%d%H}')
    print(f'Ending time:   {last:%Y%m%d%H}')
    print(f'Days checked: {ndays}')
    print(f'Days with issues: {nbad}  (missing files: {tot_missing}, small files: {tot_small})')
    print('')
    return {'dir': objects_dir, 'first': first, 'last': last,
            'ndays': ndays, 'nbad': nbad}


def main():
    interval = int(dataset['data_time_interval'])
    if interval <= 0 or 24 % interval != 0:
        print(f"data_time_interval = {interval} must evenly divide 24.", file=sys.stderr)
        return 1

    objects_dirs = sorted(d for d in glob.glob(output['data_dir'] + '/*/*_*h/thresh*/objects')
                          if os.path.isdir(d))
    if len(objects_dirs) == 0:
        print(f"No LPO directories found under {output['data_dir']}"
              + "/{label}/{filter}_{accum}h/thresh{thresh}/objects", file=sys.stderr)
        return 1

    results = []
    any_issues = False
    for d in objects_dirs:
        r = check_objects_dir(d, interval, output['sub_directory_format'], min_file_size)
        if r is None:
            any_issues = True
        else:
            results.append(r)
            any_issues = any_issues or r['nbad'] > 0

    if len(objects_dirs) > 1:
        print('Overall summary:')
        for r in results:
            print(f"  {r['dir']}: {r['first']:%Y%m%d%H} to {r['last']:%Y%m%d%H}, "
                  f"{r['nbad']} of {r['ndays']} days with issues")
        for d in objects_dirs:
            if d not in [r['dir'] for r in results]:
                print(f'  {d}: no LPO files found')

    return 1 if any_issues else 0


if __name__ == '__main__':
    sys.exit(main())
