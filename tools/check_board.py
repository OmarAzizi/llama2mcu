#!/usr/bin/env python3
"""Compare the tokens in a board benchmark log with the laptop's.

usage: check_board.py <serial_log> [ref_dir]
"""
import re
import sys


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    ref_dir = sys.argv[2] if len(sys.argv) == 3 else "ref"
    text = open(sys.argv[1], errors="replace").read()
    blocks = re.findall(r"BEGIN ([^\r\n]*)(.*?)\bEND\b", text, re.S)
    if not blocks:
        sys.exit("no complete BEGIN..END block in the log")
    head, body = blocks[-1]
    ctx = int(re.search(r"ctx=(\d+)", head).group(1))
    print("board:", head.strip())
    ok = True
    for p in range(3):
        got = []
        for start, ids in re.findall(rf"TOK p{p} (\d+):([ \d]*)", body):
            if int(start) != len(got):
                sys.exit(f"p{p}: serial log is missing lines near token {len(got)}")
            got += map(int, ids.split())
        with open(f"{ref_dir}/p{p}.tokens.txt") as f:
            want = [int(line.split()[2]) for line in f.readlines()[1:]][:ctx]
        same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        good = got == want
        ok &= good
        perf = re.search(rf"PERF p{p} .*", body)
        print(f"{'PASS' if good else 'FAIL'} p{p}: {same}/{len(want)} tokens match; "
              f"{perf.group(0).strip() if perf else 'no PERF line'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
