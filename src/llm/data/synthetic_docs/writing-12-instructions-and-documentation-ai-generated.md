# Instructions and Documentation

*Chapter 12 of The Writer's Companion*

Instructions tell people how to do something: assemble a shelf, install software, use a washing machine, fill in a form, run a meeting, restart a server. They look easy to write and are surprisingly hard to get right. The author knows the task so well that steps seem obvious, but the reader does not, and may be following along with one hand, in a hurry, or in an emergency. Poor instructions cause mistakes, wasted time, injuries and angry reviews. Good ones are almost invisible: the reader simply succeeds.

This chapter explains how to write instructions, guides, FAQs, README files and other documentation: how to plan and structure them, how to write steps, how to use warnings and visuals, and how to test them with real users.

## Know the user and the task

Start with the people who will follow the instructions.

- **Who are they?** Beginners or experts? What do they already know? What are they trying to achieve?
- **Where and how will they read?** On a phone while standing at the machine? In a printed manual? On a laptop beside the software?
- **What could go wrong?** Where do people usually make mistakes?
- **What is the goal?** State it: "By the end, you will have a working backup of your photos."

Then **do the task yourself**, step by step, writing down exactly what you do, in order, including the small actions you take without thinking (open the lid, press the green button, wait for the light). Better still, watch someone else do it for the first time.

## Structure of a set of instructions

A typical structure:

1. **Title:** says what the user will do ("How to replace a bicycle inner tube").
2. **Introduction:** one or two sentences on what this is for, and what the result will be. Include how long it takes and how difficult it is.
3. **Warnings and prerequisites:** safety notes, what you need to know or have.
4. **Materials and tools:** a list of everything needed, with quantities.
5. **Steps:** numbered, in order.
6. **Result and checks:** how to know it worked.
7. **Troubleshooting:** common problems and fixes.
8. **Next steps or related information.**

Not every document needs all parts, but the order is helpful: the reader gets the big picture before the detail, and can gather everything before starting.

## Writing the steps

### One action per step

*Weak:* "Remove the cover, disconnect the cable, unscrew the panel and lift out the old battery."

*Better:*

1. Remove the cover.
2. Disconnect the cable from the battery.
3. Unscrew the four screws holding the panel.
4. Lift out the old battery.

Short steps are easy to follow and check off. Two actions that must occur together (hold the button while turning the dial) can share a step, but say so clearly.

### Start with a verb in the imperative

"Press", "Open", "Select", "Pour", "Check". Address the reader directly ("you") or use the imperative. Avoid the passive ("The lid should be removed") and vague nouns ("Perform removal of the lid").

### Put conditions before actions

Tell the reader the condition first, so they do not do the action before reading it.

*Weak:* "Press the red button if the light is flashing."

*Better:* "If the light is flashing, press the red button."

### Be specific and measurable

- *Weak:* "Tighten the bolt firmly." *Better:* "Tighten the bolt until it stops turning, then give it another quarter turn."
- *Weak:* "Wait a while." *Better:* "Wait 10 minutes."
- *Weak:* "Add some water." *Better:* "Add 250 ml of water."
- *Weak:* "Click the button." *Better:* "Click **Save** at the bottom right of the window."

Use the exact names of buttons, menus and parts, as they appear on the device or screen, and be consistent. If a part has two names, introduce both once ("the stopcock, or main water valve") and then keep to one.

### Say what the user should see

Include expected results after key steps: "The light turns green." "A message appears: 'Backup complete'." "The tap should now stop dripping." This lets the user confirm they are on track, and notice when they are not.

### Explain the reason when it matters

A brief "because" helps people remember and adapt: "Turn off the water first, so that it doesn't spray when you remove the washer." Do not overload steps with explanation; place longer reasons in a note.

### Order steps correctly

Follow the sequence in which things must be done. Warn the user about the point of no return ("After this step, the data cannot be recovered"). Group related steps into stages with headings if the procedure is long ("Part 1: Prepare the surface", "Part 2: Apply the paint").

### Number the steps, and bullet the options

Use numbers for sequence. Use bullets for lists in which order does not matter (tools, options, alternative methods). Use sub-steps (a, b, c) sparingly.

## Warnings, cautions and notes

Use special formatting for safety information, so that it is noticed. A common convention:

- **Danger:** immediate hazard that will cause death or serious injury.
- **Warning:** a hazard that could cause death or serious injury.
- **Caution:** a hazard that could cause minor injury or damage.
- **Note:** helpful information.

Rules:

- **Place a warning before the step it applies to,** not after. The reader may already have done it.
- **State the hazard, the consequence and how to avoid it:** "Warning: the blade is sharp. You may cut yourself. Wear gloves."
- **Keep warnings specific and few.** Too many warnings are ignored.
- **Use clear, strong language,** not vague phrases like "be careful".

## Visuals

Photos, diagrams, screenshots and videos can show what words cannot.

- **Place a picture next to the step it illustrates.**
- **Label and annotate:** arrows, numbers and callouts to highlight the relevant part.
- **Keep them clear and uncluttered,** at a size that can be read.
- **Show the right view:** from the user's point of view.
- **Update screenshots** when the software changes.
- **Do not rely on colour alone,** and add alt text for screen readers.
- **Use a short video** for movements that are hard to describe in text, but keep a written version, since many people prefer to scan.

## Writing for software and technical users

Documentation for software, APIs and systems follows the same principles, with extras.

### Types of documentation (a useful distinction)

- **Tutorials:** learning-oriented, taking a beginner by the hand through a first success.
- **How-to guides:** task-oriented, giving steps to solve a specific problem.
- **Reference:** information-oriented, a complete, accurate description of features, parameters and options.
- **Explanation:** understanding-oriented, discussing background, design and reasoning.

Mixing them in one document confuses readers. Many successful projects keep them separate.

### Code and commands

- **Use code formatting** for commands, filenames and code, and show them exactly as they should be typed.
- **Provide copy-pasteable examples** that run, and test them.
- **Say what the example does,** and what output to expect.
- **Show the context:** the working directory, the version, the operating system.
- **State prerequisites:** versions, accounts, permissions.
- **Warn about destructive commands** (those that delete data or cost money).
- **Explain error messages** and fixes.

*Example.*

> ### Install the tool
>
> **Requirements:** Python 3.10 or later.
>
> 1. Open a terminal.
> 2. Run:
>    ```
>    pip install exampletool
>    ```
> 3. Check that it worked:
>    ```
>    exampletool --version
>    ```
>    You should see a version number such as `1.4.2`.
>
> **If you see "command not found":** close and reopen the terminal, and make sure Python's scripts folder is on your PATH.

### The README

A README is the front door of a project. It should say:

1. **What it is,** in one or two sentences.
2. **Why it exists** (the problem it solves).
3. **How to install it.**
4. **A minimal working example** (quick start).
5. **How to use it** (links to further documentation).
6. **How to get help,** and how to contribute.
7. **Licence.**
8. **Status and limits.**

Keep it current, and test the install steps on a clean machine.

### Comments and changelogs

Code comments should explain *why*, not restate *what*. A changelog should state, for each version, what changed in terms the user cares about: new features, fixes and breaking changes.

## Policies, procedures and standard operating procedures

At work, written procedures (SOPs) ensure consistency and safety. Good ones:

- **State purpose and scope.**
- **Identify roles** (who does what).
- **Give clear steps,** in order, with decision points.
- **Include forms and checklists.**
- **Say what to do when something goes wrong,** and whom to call.
- **Have an owner, a version and a review date.**
- **Are tested** by someone who was not involved in writing them.

Flowcharts are often better than prose for branching decisions.

## FAQs

Frequently asked questions work when they are based on real questions, in the user's words.

- **Order by frequency or by task,** not by the company's structure.
- **Phrase questions as users would** ("How do I reset my password?").
- **Give the answer first,** then details.
- **Link to full instructions** instead of duplicating them.
- **Update regularly,** and remove outdated entries.
- **Do not hide important information** that should be in the main product or service documents.

## Checklists

A checklist is a compact set of instructions for tasks that must not be skipped (preflight, packing, shutdown, handover).

- **Keep it short:** five to nine items for most, more for complex tasks, in sections.
- **Phrase each item as a verifiable action:** "Passport in bag", not "Documents".
- **Order by the sequence of the task.**
- **Distinguish items to "do" from items to "check".**
- **Test and refine it** in use.

## Language and tone

- **Plain language.** Use common words, short sentences and consistent terms.
- **Direct address.** "You" and imperatives.
- **Neutral, helpful tone.** Do not blame the user ("You must have done it wrong"). Say "If the light does not turn green, check the cable."
- **Avoid unnecessary words** and cheerfulness that irritates ("Simply...", "Just...", "Easy!"). These words make people feel stupid if they struggle.
- **Define jargon,** and avoid abbreviations.
- **Write for translation** where relevant: simple structures, no idioms, consistent terms.
- **Accessibility:** headings, lists, alt text, readable fonts, enough contrast.

## Testing instructions

The writer is the worst tester of their own instructions. Test with a real user.

1. **Choose a person** like your target reader who has not done the task.
2. **Give them the instructions and the materials,** and ask them to complete the task, thinking aloud.
3. **Do not help,** unless they are in danger. Observe where they hesitate, misread or make mistakes.
4. **Note every problem.** Each one is a flaw in the document, not in the user.
5. **Revise,** and test again with someone new.
6. **Check regularly** that the instructions still match the product or system.

If you cannot test with another person, put the document aside for a few days, then follow it exactly, literally, as if you knew nothing.

## A worked example: before and after

*Before:*

"To change the filter, first you need to turn the thing off and then take off the front part, which sometimes needs a bit of force, and then the old filter can come out and the new one put in, making sure it's the right way up, and then put the front part back and switch it on again."

*After:*

> **Replace the air filter** (about 5 minutes; no tools needed)
>
> **You will need:** a new filter, model AF-200.
>
> **Warning:** Switch off and unplug the unit before you begin. The fan could start and injure your fingers.
>
> 1. Switch off the unit, and unplug it from the wall.
> 2. Pull the front cover towards you. It clips on at the top, so you may need to pull firmly.
> 3. Slide out the old filter. Note the arrow on its edge: it points up.
> 4. Insert the new filter with the arrow pointing up.
> 5. Push the front cover back until it clicks.
> 6. Plug in the unit and switch it on. The green light should come on.
>
> **If the light stays red:** the cover is not fully closed. Remove and refit it.

*What changed:* a title that says the task; time and tools; a warning before the action; short numbered steps; specific terms; expected results; and a troubleshooting note.

## Common faults

- **Skipping steps** that seem obvious.
- **Several actions in one step.**
- **Vague quantities and times.**
- **Inconsistent names** for the same item.
- **Warnings after the dangerous step.**
- **No expected results,** so the user cannot tell if they are on track.
- **Outdated screenshots and steps.**
- **Instructions that describe the product, not the task.**
- **Burying prerequisites** halfway through.
- **No testing.**

## Key ideas

- Know the user and the task, and do the task yourself before writing.
- Use a clear structure: goal, prerequisites, materials, numbered steps, results, troubleshooting.
- One action per step, imperative verbs, conditions first, specific quantities and exact names.
- Place warnings before the relevant step, specific and few.
- Use visuals, and for software provide tested, copy-pasteable examples.
- Test with real users and fix every problem you find.

## Practice

1. Write instructions for a simple task you do (making tea, setting an alarm), and have someone follow them exactly.
2. Rewrite a confusing set of instructions you have encountered.
3. Create a one-page checklist for a task where people often forget something.
