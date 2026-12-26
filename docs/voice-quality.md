# Voice quality on the Raspberry Pi 5

Implementation plan for the LVA fork, based on `462b9f6`. The user runs the device trials. [Current behavior](behavior.md) remains authoritative until each change ships.

The goal is to interrupt a loud reply reliably, keep listening to a person over background noise and avoid reacting to the TV or the assistant's own voice. Keep the existing Home Assistant (HA) Assist pipeline, Russian commands, OpenRouter, timers, announcements and peripheral overlay.

## How to use this plan

Apply one change at a time. Try it in the room, keep it only if it helps, then decide whether the next change is needed. Use existing logs and listening tests. No separate diagnostics project, continuous audio recording or new telemetry is required.

| Stage | Change | Where | When |
|---|---|---|---|
| 1 | Make spoken Stop end the conversation | LVA | First |
| 2 | Cancel the speaker's echo | PipeWire and satellite Compose | At normal listening volume |
| 3 | Verify suspected wake and stop words | LVA, optionally HA | Test each word separately |
| 4 | Improve command transcription in noise | LVA or PipeWire | Only if speech still gets lost |
| 5 | Recognize familiar speakers | Optional local component | Only if TV speech still causes activations and the household wants profiles |

## 1. Make spoken Stop final

On December 26 at 19:22:30, the Stop model scored 0.634 against a 0.500 cutoff during a reply about the living room lights. Playback stopped. HA had requested a follow-up, so LVA reopened the microphone after 0.5 seconds and HA returned `stt-no-text-recognized`. This explains the error. The log alone cannot identify who or what produced the sound.

**Change.** In Standard mode with `INTERRUPT_ON_WAKE_WORD=1`, give a spoken Stop during a reply its own handler in `pipeline/standard.py`. The current handler is shared with peripheral stop. Preserve peripheral behavior, the default mode and Second verification.

1. Before stopping playback, invalidate the old reply callback and pending follow-up. Stop streaming and abort an outstanding HA run only if still open. Ignore late events from that run until the next accepted RUN_START. ESPHome events lack turn IDs. Stop the trial if canceled events arrive after that boundary.
2. Complete speech cleanup exactly once. Release the speech stop-word request, restore conversation ducking, notify HA of playback completion and emit the normal speech-finished and idle events as appropriate. Do not play an end chime or start another listening turn. Preserve independent timer and announcement ownership.
3. Keep natural follow-ups and the existing Okay Nabu replacement path. A spoken Stop during a ringing timer must still silence it, including when a reply overlaps. Preserve announcement behavior.

**Try it.** Interrupt a follow-up question with Stop, wait ten seconds and check for silence, idle and no new HA request. Verify a fresh Okay Nabu starts a working turn. Repeat with streamed speech before RUN_END. Let the same question finish naturally and verify exactly one follow-up. Interrupt again with Okay Nabu and a command without a pause. Verify one new command and no old reply. Repeat with a timer and after reconnecting.

**Regression checks.** Cover synchronous and delayed player callbacks, late HA events and the timer overlap in unit tests. Add a separate opt-in E2E case alongside the existing default follow-up test. Update [the behavior contract](behavior.md) in the implementation change. Keep the default test intact.

## 2. Remove speaker echo before detection

Both phrases worked at low volume. At normal volume the Pi used the BY Y02 input directly, with no visible PipeWire echo-cancel source. This makes playback interference the first acoustic problem to address. Changing a global threshold could make quiet voices harder to hear.

**Change.** Trial [PipeWire WebRTC echo cancellation](https://docs.pipewire.org/page_module_echo_cancel.html) on the host. Bind its capture and playback sides to the physical BY Y02 devices. Route LVA playback through the virtual echo-cancel sink and use the cleaned virtual source for LVA input. Select their actual device names with `AUDIO_OUTPUT_DEVICE` and `AUDIO_INPUT_DEVICE`. Verify the live streams use both endpoints. A microphone-only change can leave the canceller without the playback reference.

**Try it.** Keep distance, models, thresholds and room conditions fixed. Compare direct audio with cancellation at the same normal volume. Play the living-room reply and longer stories. First stay silent, then say Okay Nabu plus a command or Stop on separate trials. Check for false stops, missed interruptions, clipped first words and degraded transcription. Repeat from across the room. Include a quiet-volume control.

**Keep or revert.** If the normal-volume result improves without harming quiet speech, persist the host configuration and Compose device choices and verify them after reboot. Otherwise restore the original device selections and unload only the trial configuration. Check routing and distortion before adding another filter. A separate TV is absent from the speaker reference, so this step cannot reliably cancel its dialogue.

## 3. Reject false activations before interrupting

**Okay Nabu.** Test [HA Voice Support](https://www.home-assistant.io/integrations/voice_support/) with the existing Second-verification pipeline for idle wake-ups. Check that the *Active voice pipeline* sensor shows *Second-verification* before counting a trial, since LVA can fall back to Standard. It checks similar-sounding phrases and can help with TV dialogue. It does not verify Stop. In this fork, switching pipelines also loses Standard interruption. Keep Standard for everyday use until both requirements work together.

For active replies, try a local second check only if false wakes persist. Keep a bounded in-memory audio window around the candidate. Verify before stopping the player or aborting HA. On acceptance, hand off once with the start of the command intact. On rejection or timeout, leave the original turn alone. Discard pending audio and results on mute, disconnect or a changed turn. Do not send speculative replacement requests to HA.

**Stop.** If false stops persist after stage 2, compare the existing detector with a reply-only confirmation rule using successive model scores. The model already uses a sliding window. Retain the extra check only if it reduces false stops without missing short intentional ones or adding noticeable delay. Leave timer and announcement sensitivity unchanged. Do not infer a new cutoff from one score.

**Try it.** Compare replayed TV dialogue containing near matches, actual wake phrases, assistant speech alone and a person speaking over each. Count false wakes and false stops separately. Include quick repeats at the follow-up boundary. If HA returns `duplicate_wake_up_detected`, compare the follow-up start, other satellites and accepted wake times. Treat that as a separate HA rejection. Do not retry blindly or disable duplicate protection.

## 4. Improve speech in background noise if needed

If activation succeeds but words are missed, compare the existing WebRTC noise suppression with suppression off, keeping echo cancellation fixed. Try one alternative such as [RNNoise](https://github.com/xiph/rnnoise) only if needed. Avoid stacking suppressors. Compare the same short Russian commands at near and far positions with household noise and TV dialogue. Score the actual transcript and intended action separately. Keep the simplest configuration that improves both without audible lag, capture gaps or worse quiet speech.

## 5. Consider familiar voices only if needed

A TV can say the real wake phrase. Phrase verification alone cannot establish who spoke. If this remains a practical problem, decide whether guests must retain access before collecting voice samples. Compare a local speaker verifier against the best result from stages 1–4. Check familiar voices, guests, TV presenters and recordings of familiar voices. Short Stop utterances may be insufficient for identification. Never require a voice match to silence a timer.

Only proceed with consent, local profile storage, deletion and a profile-free fallback. Treat a match as a preference signal, never authorization. Skip this stage if the improvement does not justify enrollment, latency and maintenance.

## Trial record and release checks

Use the [satellite test and rollback procedure](interruption.md). Keep the known-good image digest and preferences before deployment. For each experiment, record the build, changed setting, volume, distance, attempts, successful commands, unwanted activations per hour of TV, interrupted replies without user input and any obvious delay. Start with ten attempts per phrase per condition. A short trial screens alternatives and cannot establish a daily false-trigger rate.

For each retained code change, run the repository formatters, lint, unit tests and affected virtual-audio E2E scenarios. Report device results separately. Virtual audio verifies turn handling but does not reproduce room echo. Review additional dependencies separately before adoption. Keep the existing idle mute workaround during trials and flag runs that overlap it.
