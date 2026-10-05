"""
Run every Q* study on every organ, one process per (study, organ) so GPU
memory is released in between. Each study resumes from its own JSONL file,
so re-running this after an interruption only does what is missing.

    python run_native_studies.py                 # everything (several hours)
    python run_native_studies.py --organs brain --studies geometry,detection

Progress goes to the console and to results/native/run.log.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main(a):
    log_path = os.path.join(HERE, "results", "native", "run.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        def say(m):
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        for study in a.studies.split(","):
            for organ in a.organs.split(","):
                say(f"start {study} {organ}")
                t0 = time.time()
                p = subprocess.Popen([sys.executable, os.path.join(HERE, "study_native.py"), study,
                                      "--organ", organ, "--subjects", str(a.subjects)],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     cwd=HERE)
                for line in p.stdout:
                    line = line.rstrip()
                    if line:
                        print(line, flush=True)
                        log.write(line + "\n")
                        log.flush()
                rc = p.wait()
                say(f"end {study} {organ}: exit {rc} after {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--studies", default="geometry,calibration,detection,misalignment")
    p.add_argument("--organs", default="liver,spine,brain")
    p.add_argument("--subjects", type=int, default=30)
    main(p.parse_args())
