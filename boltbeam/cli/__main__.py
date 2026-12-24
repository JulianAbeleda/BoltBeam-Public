from boltbeam.cli import main
import sys
if sys.argv[1:3]==["session-ab","--ncu-pass-counter"]:
  from boltbeam.profiler.ncu_counters import family_pass
  sys.argv[2:]=family_pass(sys.argv[3],sys.argv[4:])
raise SystemExit(main())
