#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
def build_parser():
    p = argparse.ArgumentParser(description='Generate synthetic PIV images from a jobfile')
    p.add_argument('--jobfile', '-j', required=True, help='Path to jobfile JSON (e.g. examples/demo_vortex_job.json)')
    p.add_argument('--verbose', action='store_true', help='Enable verbose output')
    return p
def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    jobfile = Path(args.jobfile)
    if not jobfile.exists():
        print(f"ERROR: jobfile '{jobfile}' not found. Looked in: {Path.cwd()}", file=sys.stderr)
        sys.exit(2)
    # ensure package root in sys.path
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    from piv_image_gen.jobfile import load_jobfile
    from piv_image_gen.image_gen import ImageGen
    job = load_jobfile(str(jobfile))
    ImageGen(job, verbose=args.verbose)
    print('Done. Generated images are in', job.get('ProjectRepository','output'))
if __name__ == '__main__':
    main()