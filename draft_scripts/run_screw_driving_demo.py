"""Replay a floating Wuji 2.2 screw_driving episode on Motrix."""

from turn_demo import main

from tracks.track4_language_atomic.tasks.screw_driving.policy import ScriptPolicy

if __name__ == "__main__":
    main(ScriptPolicy)
