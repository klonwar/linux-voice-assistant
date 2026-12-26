# Testing wake interruption on one Standard satellite

Enable `INTERRUPT_ON_WAKE_WORD=1` in the container environment or pass `--interrupt-on-wake-word`. Keep the existing wake model, sensitivity, assistant, echo cancellation, mute recovery automation and `LISTEN_DURING_WAKE_SOUND` setting. The last option controls the first chime. Turn interruption off by removing its flag and restarting. See [behavior and limits](behavior.md#talking-to-the-assistant).

## Before a separately approved deployment

Record the running container image ID and immutable registry digest with `docker inspect` and `docker image inspect`. Save a local image archive and back up the mounted preferences and Compose configuration outside the deployment directory. Verify the archive and backup. Use an immutable candidate image reference. A workflow with `--pull always` must not use a floating tag for rollback. To roll back, restore preferences and configuration, pin the recorded digest or load the archive with pulling disabled, and verify the image ID and normal wake behavior.

## Trial

1. Enable debug logging for the trial. Check the installed HA version, Standard selection, microphone mute state and overlay connection. With the option off confirm that a second wake does nothing during speech.
2. With the option on, repeat “Okay Nabu” followed immediately by “включи свет” during dictation, during a long wait for a story about Rome, and while the story plays. Repeat with streamed speech and a pending follow-up. For every trial verify one new start, a complete transcript, one light command, no further story or old follow-up and a successful next wake after idle.
3. Compare timestamps of detector acceptance, `Wake interruption ready`, the first replacement audio and HA RUN_START. Record buffering separately. Inspect HA cancellation and the ordering of old RUN_END relative to the next RUN_START. Stop the trial if canceled events arrive after the new start.
4. Repeat with quick successive wake phrases, mute during handoff, the idle recovery mute pulse, disconnect and reconnect, a ringing timer and a voice announcement. Verify timer continuity, preserved announcement playback, no buffered speech after cancellation, and overlay transitions without a stale idle.
5. Play TV dialogue and assistant speech containing the wake phrase, then repeat with the user speaking over them. Record false wakes and missed wakes separately, with volume and echo cancellation settings. The detector cannot authenticate the speaker. Disable interruption if the acoustic setup is unsuitable.

Keep device measurements separate from automated tests. The virtual microphone tests use a fake HA peer and cannot establish provider cancellation, actual acoustic isolation or Pi latency.
