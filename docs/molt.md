# Molt: the swarm tunes itself

How fast a model answers depends on how it is split between your devices, and the planner's first guess comes
from short benchmarks. Molt checks that guess against real use. While nobody is using the swarm, it tries small
changes to a running model, measures them, and keeps only the ones that help.

## What it tries

- **Moving a few layers** off the device whose part takes longest per word, to a neighbour in the ring. A model
  with 32 layers moves 4 at a time, then 2.
- **One thread fewer** on a device running its part on the processor. More threads than fast cores often makes
  words slower and uneven.

Molt never goes past a device's own limits: its memory and processor shares, battery and "Help the swarm"
choices still apply, and a change that doesn't fit is not tried. It tunes models split across two or more
devices. Models on one device, models with copies, and models running a private chat are left alone.

## What it keeps

A change is kept only if both are true:

1. **Faster:** at least 5% more words per second, measured twice (both times must win), on fixed prompts.
2. **Same answers:** splitting a model elsewhere changes where numbers are rounded as they pass between devices.
   That can flip a near-tie between two words, and a reply written freely then drifts apart. Comparing whole
   replies would reject every change. Instead, both layouts predict each next word of the same reference
   replies (the starting layout's), and at least 95% of the predictions must agree. Rounding flips a few
   near-ties; a broken change disagrees nearly everywhere.

Kept changes are learned per model. When the model starts again on the same devices (on the same GPUs), it
starts the tuned way. If a device is missing or memory is short, it starts as the planner lays it out.

## Where to see it

- **Models:** the running model's card says *Tuned by Molt · 15.3 → 18.3 words/s*. **What changed** lists the
  changes, newest first.
- **Coord.** (owner and admins), section *Molt*:
  - switch it off or on (on by default);
  - choose when it may run: *When idle* (after 10 minutes with nobody using the swarm) or *Only at night*
    (1 to 6 am on your clock, and idle);
  - see the last run, including the changes that weren't faster, and **Run now**;
  - see every change it kept, with **Undo** on each and **Undo all**.
- **Settings:** *Let Molt tune* each of your own devices. Switched off, Molt never moves layers to or from it or
  changes its threads.

**Undo** puts the old setting back at once; a running model reloads once. Undoing a change also undoes later
changes to the same model, since they were measured on top of it.

Molt stops a run early if someone starts using the swarm, and puts the model back the best way it has found
so far. A run tries up to four changes; each one restarts the model, so it takes a few minutes.

## Not yet

- Suggestions for things Molt can't change itself ("bazzite has 18 GB unused: raise its memory share").
- Trying other quantizations, chunk sizes or speculative decoding settings.
- A report you can review and send as a GitHub issue (Molt-report).
