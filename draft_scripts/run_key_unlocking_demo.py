"""Replay a floating Wuji 2.2 key_unlocking episode on Motrix."""

from turn_demo import main

from tracks.track4_language_atomic.tasks.key_unlocking.policy import ScriptPolicy

if __name__ == "__main__":
    main(ScriptPolicy)
