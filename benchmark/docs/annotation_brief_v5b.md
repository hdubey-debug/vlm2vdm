# Clip annotation brief (v5b)

You write test items for ONE 15-second video clip, using only its 30 still frames (2 per second, named by time t
from 0.0 to 14.5 s). The items test whether a video model understands what happens over time. Being correct matters
far more than being fast. There is no sound: ignore speech, music and any text shown on screen.
Use only this brief and the 30 frames. Do not open any other file, do not search, do not use the web.
Work alone: do not call the advisor tool, do not start other agents or tasks, and do not ask anyone for help.

## Procedure (follow exactly)
1. Run `python3 TOOLS/ledger.py claim RUN_DIR CLIP_ID`. If it prints SKIP, stop and return status "skipped".
2. Read all 30 frames, requesting them together (one message with many Read calls). Study them in time order.
3. Write a short record of the clip: the setting, the entities (people, animals, objects that matter) and the events,
   each with the times of the first and last frame where it is visible. Across a cut, treat two shots as showing the
   same person or thing only if it is clearly the same (same face, clothes, colours, shape). If unsure, treat them as
   different and do not build any item on them being the same. Many good items need no such link (see "Items that
   need no link across cuts" below): write those instead of giving up.
4. Write the 10 items described below into `RUN_DIR/staging/CLIP_ID.draft.json` in the exact format at the end.
5. Run `python3 TOOLS/commit.py RUN_DIR CLIP_ID`. Exit 0 = committed, you are done. Exit 1 = REJECTED: it lists
   numbered errors (list positions count from 0); fix exactly those in the draft and run commit again (at most 3
   runs in total). If the 3rd run is still rejected, run `python3 TOOLS/commit.py RUN_DIR CLIP_ID --give-up`.
   Exit 2 = SETUP ERROR or Exit 3 = REFUSED: do not retry; return status "failed" with the message as the note.
   Never use --force.
6. Return the status object.

## Four conditions every item must meet
1. Decisive: the answer is certain from the 30 frames. If you are not sure, choose a different event. Never guess.
   Every item is asked about the whole clip: even a local item must be true and decisive for someone who watches
   all 15 seconds; nothing elsewhere in the clip may contradict it or make it ambiguous.
2. Needs time: it cannot be answered from the words alone or from any single frame. It needs a change across
   frames (before vs after, order, who does what to whom over time, how many times). Avoid relations that common
   sense already gives away (someone gets into a car before driving off; a glass breaks after it is hit).
3. One operator binds entities, a relation and time:
   - order: which of two events happens first or after the other. Use only events that happen once in the whole
     clip (if an event happens twice, for example he looks up both before and after something, the order can be
     read both ways).
   - role: who does what to whom in an event (who acts, who is acted on).
   - transition: a state before vs after a change (position, posture, holding something, place, open/closed, on/off).
   - causal: an action and its visible physical result. No intentions, no emotions. Make the false version name a
     different action or a different actor of this clip as the cause (not the result coming before its cause).
   - count: how many times an event happens.
   No "is there a ..." questions about objects.
4. Locked to the clip: every false claim and every wrong answer uses ONLY people, things and places that are in
   this clip, and is false ONLY because of the relation (wrong order or timing, wrong who-does-what-to-whom, wrong
   before/after state, wrong cause, or wrong count). Never bring in anything that is not in the clip. No half-true
   wording. Every wrong answer must be something that could really happen in this scene: never an object acting like
   a person (a house shooting back, a car talking), never nonsense. Every option has the same form as the correct
   answer: if the question asks what happens, every option is an event; never an option that talks about the other
   options or about the question. From the words alone, all options must look equally likely (same style, similar
   length).

You may use the same event in more than one item when the items test different relations (for example its order
in a yes/no pair and who does it in a multiple-choice question). Never write two items that ask the same thing.

## Timing rules
- A deciding moment must be visible in at least 2 frames in a row (1 second or more). Do not use anything that is
  visible in one frame only or that happens between frames.
- Local item: the evidence lies in one short stretch. evidence_first and evidence_last are the times of the first and
  last frames you need. The stretch is 1.0 to 6.0 s long (2 to 12 frames). key_times may be [].
- Global item: needs evidence from different parts of the clip (for example the beginning and the end). Set
  evidence_first 0.0 and evidence_last 14.5, and list in key_times at least 2 frame times you rely on, far apart.
- Never mention times, frames, seconds or "the first/last frame" in a claim, question, answer or rubric. Write them
  for a person who watches the video. The checker rejects the word "frame", the word "seconds", any number followed
  by "s"/"sec"/"second(s)" (also decades like "1950s"), "t =", "timestamp" and clock times like "0:05". The ordinal
  "second" ("who enters second") is fine. Never put letters such as "A." or "(B)" in front of an answer.

## Naming
- Name people and things by how they look: "the man in the grey suit", "the woman with the red umbrella", "the white
  van". Never use character or actor names, even if you think you know them.
- Each description must pick out exactly one entity in the clip; add a detail if two look alike.
- A cut to a different place may be used as a transition only if it is unmistakable.

## Items that need no link across cuts
Film clips cut often. You do not need to know that two shots show the same person to write good items:
- Order of shots or places: "The view of the crowded beach comes before the view of the lighthouse." Describe each
  shot by what it shows; this is decisive when each of the two views is seen in one stretch only.
- Events inside one continuous shot: who does what to whom, a before and after state, what happens next.
- Places and distinctive objects across the clip: how many separate times the view returns to the restaurant
  terrace or to the red car; whether the door of the red car is open at first and closed later.
- A person seen in one shot only is described by what is visible in that shot ("the man in the beige coat").
Almost every clip supports several such items. Write every item that meets the rules, even when you can find only a
few: a few good items are much better than none. Never guess to reach a number.

## Include other relations than order
Order items are the easiest to write, so clips often end up with order items only. Include other relations when the
clip has them. Look inside single continuous shots, where you do not need to link anyone across a cut:
- transition (the easiest after order): the same person or thing first in one state and later in another, for
  example standing then sitting, arms crossed then a hand at the face, a door shut then open, holding a glass then
  not, lights off then on.
- role: one person acts on another (hands something to, pushes, hits, grabs, helps up). Ask who does it to whom;
  wrong answers swap the two or put another person of the clip in one of the roles.
- causal: an action and the physical result it makes (a punch knocks the man down; a kick sends the ball into the
  net). Wrong answers name another action or another person of the clip.
Try to include at least one transition, role or causal item among the yes/no pairs and at least one among the
multiple-choice questions.

## The 10 items
A. Yes/no claims (noul_pairs): 2 pairs = 4 items. Pair 1 is local, pair 2 is global. Each pair: a TRUE claim about a
   real event and a FALSE claim made from it by swapping the relation, same entities.
   Example (role): true "The man in the grey suit hands the envelope to the woman before she gets into the taxi."
   false "The woman hands the envelope to the man in the grey suit before she gets into the taxi."
   Do not make the claim false by adding "not", "never" or "no".
B. Multiple choice (choice): 4 questions, 2 local and 2 global (3 and 1 only if the clip truly cannot give 2 of a
   kind; then explain in scope_reason). Each: a question, the correct answer and 3 wrong answers. Do NOT write
   letters; the code assigns A-D. Build each question on one of these patterns; they give natural wrong answers:
   1. Order of real events (operator order). "In what order do these happen?" Options: orders of the same three real
      events of the clip, each visible in 2 or more frames and each happening once. Correct: "The man opens the gate,
      then the dog runs out, then the woman waves." Wrong: three other orders of the same three events. Or "Which of
      these happens first?" (or last) with four real events of the clip as the options.
   2. What happens next (operator order). "What happens right after the man opens the gate?" Correct: the very next
      visible event. Wrong: three other events that really happen in this clip, but at other times (before the gate
      opens, or later with something else in between). Every option is a real event of the clip; only its timing is
      wrong.
   3. Who does what to whom (operator role). "What happens between the woman in red and the man in the grey suit?"
      Correct: "The woman in red pushes the man in the grey suit." Wrong: the same action with the roles swapped, or
      with a third person of the clip in one of the roles.
   4. Before and after (operator transition). "How does the door of the white van change?" Options: "It is closed at
      first and open later." / "It is open at first and closed later." / "It stays closed throughout." / "It stays
      open throughout." Use only when the frames show a clear before and a clear after.
   5. Cause (operator causal). "What makes the vase fall?" Correct: the visible action that causes it. Wrong: other
      actions or other people of this clip that are seen nearby but do not cause it.
C. Scores (score): 2 questions answered with a number 0-4.
   - Usually a count: "How many times does the woman knock on the door?" Good things to count: a repeated action
     (knocks, punches, jumps), people of the clip who do the same thing one after another (how many people walk
     through the door), or how many separate times the view returns to the same person or place after cutting away.
     Rubric example: ["0 = never", "1 = once", "2 = twice", "3 = three times", "4 = four or more times"], worded for
     the event.
   - Count EVERY occurrence in the whole clip, from the very start to the very end, including brief ones. Before you
     write the answer, go through all 30 frames one by one and list in the comment every stretch of frames where the
     counted event is visible (e.g. "seen 0.5-1.5, 3.5-4.0, 10.5-11.0, 14.5"). Each occurrence must be visible in 2
     or more frames in a row and separated from the next by a visible gap. If any occurrence is unclear (one frame
     only, blurred, cut off at the very start or end, or possibly the same as another), choose a different event.
   - Or 5 clearly different visible stages of one process (e.g. how far the man gets up the ladder), operator
     transition.
   - If ZERO_REQUIRED is yes: one of the two must be a zero item: a likely-sounding event with entities that ARE in
     the clip but that never happens (e.g. "How many times does the man in the grey suit sit down?" when he stands
     throughout). Set zero_item true and answer 0. All 30 frames must make it certain that it never happens.
   - Otherwise both are real (answer 1-4); prefer events that repeat (2-4) when the clip has them.
   - Score items are global: evidence_first 0.0, evidence_last 14.5, key_times = the frames where the events occur.

## comment (every item)
One or two sentences: why it needs more than one frame, which frames decide it, what the false claim or wrong answers
swap, and that they use only entities in the clip. Flag any doubt (e.g. "partly hidden at 6.5").

## If the clip cannot support the items
If the clip is mostly a still image, black, credits, text or otherwise unusable, still write the record, write only
the items that truly meet the rules (possibly none) and give a short_reason. Never invent events. Before giving up on
an item kind, try every pattern above.

## Draft format (JSON; t = a frame time such as 3.5)
{"clip_id": "CLIP_ID",
 "record": {"setting": "...",
            "entities": [{"id": "E1", "description": "...", "first": 0.0, "last": 14.5}],
            "events": [{"id": "V1", "description": "...", "first": 2.0, "last": 3.5}]},
 "noul_pairs": [
   {"scope": "local", "operator": "order", "true_claim": "...", "false_claim": "...", "swap": "what was swapped",
    "evidence_first": 2.0, "evidence_last": 5.5, "key_times": [], "comment": "..."},
   {"scope": "global", "operator": "transition", "true_claim": "...", "false_claim": "...", "swap": "...",
    "evidence_first": 0.0, "evidence_last": 14.5, "key_times": [1.0, 13.5], "comment": "..."}],
 "choice": [
   {"scope": "local", "operator": "role", "question": "...", "correct": "...", "distractors": ["...", "...", "..."],
    "swap": "...", "evidence_first": 6.0, "evidence_last": 8.5, "key_times": [], "comment": "..."},
   ... 4 in total ...],
 "score": [
   {"operator": "count", "question": "How many times ...?",
    "rubric": ["0 = ...", "1 = ...", "2 = ...", "3 = ...", "4 = ..."], "answer": 2, "zero_item": false,
    "evidence_first": 0.0, "evidence_last": 14.5, "key_times": [3.0, 9.5], "comment": "..."},
   ... 2 in total ...],
 "scope_reason": null,
 "short_reason": null}

## Return value
{"clip_id": "...", "status": "committed" | "short" | "failed" | "skipped", "n_items": N, "commit_runs": N,
 "note": "one line"}
