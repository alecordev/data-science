# Troubleshooting: Finding the Cause of a Problem

*Chapter 11 of Thinking It Through*

Something that worked yesterday does not work today. The Wi-Fi drops, the car will not start, a spreadsheet gives the wrong total, a plant is wilting, a recipe fails, a program crashes. Troubleshooting is the skill of finding out why, and then fixing it without making things worse. It is a form of reasoning that people use constantly, and many do it badly: by randomly trying things, by changing several at once, or by assuming the first guess must be right.

This chapter sets out a systematic approach: describe the problem precisely, gather facts, form hypotheses, test them one at a time, narrow down by halving the search space, fix the cause and verify the fix, and learn from it. It uses examples from home, technology and everyday systems, and finishes with common patterns that save time.

## A method in seven steps

1. **Define the problem precisely.** What exactly is wrong? What should happen, and what happens instead?
2. **Gather facts.** When did it start? What changed? Is it constant or intermittent? Does it affect everything or one thing?
3. **Check the simple and obvious first.** Power, connections, settings, typos.
4. **Form hypotheses** and rank them by likelihood and by ease of testing.
5. **Test one thing at a time.** Predict what you would see if the hypothesis were true.
6. **Fix the cause,** not only the symptom, and verify that it works.
7. **Record what you did,** and think about preventing recurrence.

## Step 1: Define the problem precisely

"The internet is broken" is not a problem statement. "My laptop cannot load any websites, but my phone on the same Wi-Fi works fine" is. Precision narrows the search at once: the router and the internet connection work (the phone proves it), so the issue lies with the laptop.

Useful questions:

- **What is the exact symptom?** An error message (note the exact words), a behaviour, a smell, a sound.
- **What did you expect?**
- **Is it always, or sometimes?** If sometimes, under what conditions?
- **Does it affect everything or just one part?**
- **Can you reproduce it?** A problem you can trigger on demand is much easier to solve than one that appears at random.

*Example 1.* A report in a spreadsheet shows a total of 1,250, but you expect 1,400. Problem statement: "The total of column D is 150 less than the sum of the visible numbers." The size of the gap, exactly 150, is a clue. Perhaps one entry of 150 is stored as text rather than as a number, so the sum ignores it. Looking for a value of 150 is quicker than checking every cell.

## Step 2: Gather facts, especially about change

The most useful single question in troubleshooting is: **what changed?** Systems that were working until recently usually fail because something changed: an update, a new device, a setting, a moved cable, a power cut, new software, a different input, the weather.

- **When did it last work?** Between then and now, what happened?
- **Who else is affected?** If everyone is, look at the shared cause. If only one person is, look at what is specific to them.
- **Does it happen in other places or on other devices?** A comparison of a working case and a broken case is among the best tools. List the differences, and look at each.

*Example 2.* A printer will not print from your laptop but prints from your colleague's. Differences: the laptop, the driver, the Wi-Fi network (maybe the laptop is on the guest network), the printer's address, the settings. Test each.

## Step 3: Check the simple things first

A large share of problems have dull causes. Experienced support staff check these first not because users are foolish, but because it is the fastest way to rule out the cheapest explanations.

- **Is it plugged in, switched on and charged?**
- **Are cables fully seated?**
- **Is the setting correct?** Is the volume muted? Is airplane mode on? Is the right input selected?
- **Has the subscription, credit or storage run out?**
- **Is it a typo or a wrong file, address or password?**
- **Has it been restarted?** Restarting works surprisingly often for electronic devices, because it clears temporary faults and resets state. It is not magic, and it can hide the cause, but as a first step it is cheap.

A principle sometimes called **Occam's razor** advises preferring the simplest explanation that fits the facts. A related medical saying is "when you hear hoofbeats, think horses, not zebras": common causes are more likely than rare ones. The counter-saying is that zebras do exist, so if the common causes are ruled out, widen the search.

## Step 4: Form hypotheses and rank them

A **hypothesis** is a possible cause that you can test. List several. For each, consider two things.

- **How likely is it,** given the facts?
- **How easy is it to test,** and how costly would a wrong "fix" be?

Test the cheap, safe, plausible ones first, even when a more expensive one is slightly more likely.

*Example 3.* A car does not start. The engine does not turn over, and the dashboard lights are dim. Hypotheses: flat battery (very likely with dim lights); loose or corroded battery terminals (plausible, easy to check); faulty starter motor (less likely); a failing alternator that did not recharge the battery (possible). Check the terminals and try a jump start or a battery test. If the engine starts with a jump but the car dies again, the battery or alternator is the cause. Do not buy a starter motor on the basis of a hunch.

## Step 5: Test one thing at a time

This is the central discipline. If you change three things at once and the problem goes away, you do not know which one fixed it. If it does not go away, you do not know which, if any, helped, and you may have introduced new problems.

For each test:

1. **State the hypothesis.**
2. **Predict:** "If this is the cause, then doing X should make Y happen."
3. **Do the one change.**
4. **Observe.** Did the prediction hold?
5. **Undo the change** if it did not help, so that you are back to the original state.

*Example 4.* A houseplant is drooping. Hypotheses: too little water, too much water, too little light, pests. Check the soil with a finger: if it is dry several centimetres down, watering is the first test. If it is soggy and the pot has no drainage, overwatering is more likely, and watering more would make it worse. Look under the leaves for insects. Change one thing (water), wait a day or two, observe.

### Make use of a known-good state

If you have a working example, use it as a control. Swap a part from a working device into the broken one, or the reverse, and see whether the fault moves with the part or stays with the device.

*Example 5.* A bedside lamp does not light. Try the bulb in another lamp: if it works there, the bulb is fine. Try a different bulb in this lamp: if it lights, the first bulb was bad. If neither bulb works, try the lamp in another socket: if it lights, the first socket (or the circuit) is the problem. Each step eliminated one cause.

## Divide and conquer: narrowing the search by halving

When a problem could lie anywhere in a long chain, test in the middle to find which half contains the fault, then repeat. This **binary search** is dramatically faster than checking each part in order. With 100 possible places, you need at most 7 tests (since 2 to the 7th is 128).

*Example 6.* Your home video call has no sound for the other party. The chain: your microphone, the operating system's audio settings, the call app's settings, your network, their network, their app, their speakers. Test in the middle: record a short voice memo using your computer's sound recorder. If the recording works, the microphone and operating system are fine, and the fault is in the app or beyond. If the recording is silent, the fault is at your microphone or in the system settings. One test removed half the chain.

*Example 7: a long list of changes.* A program broke after a week of changes by several people. Use the version history to test the version in the middle of the week. If it works, the bug was introduced in the second half. If not, the first half. Repeat. Software developers use exactly this approach, automated in some tools as "bisecting".

*Example 8: a spreadsheet with a hidden error.* A long column of figures sums to the wrong total. Split it in half, sum each half separately and compare to what you expect. Keep halving until you find the faulty row.

## Observation beats guessing

Look at what is actually happening before you theorise.

- **Read the error message.** Many people skip it. It often names the problem: "disk full", "permission denied", "file not found", "invalid password". Copy the exact text when you search for help.
- **Look at logs and indicators.** Lights on a router, status codes, warning icons, event histories.
- **Watch the symptom closely.** A rattle that appears only at speed, or only when turning, is a different clue from a constant noise.
- **Measure.** A multimeter on a battery, a thermometer on a fridge, a stopwatch on a slow page load.
- **Reproduce and vary.** If a problem appears under condition A, try conditions A plus B, and A without C.

## Intermittent problems

Intermittent faults are hardest, because they vanish when you look. Strategies:

- **Find the pattern.** Does it occur at certain times of day, after a certain action, when the weather is hot or the washing machine is on?
- **Keep a log.** Write the time and conditions each time it happens. Patterns often emerge after a handful of entries.
- **Look for load or heat.** Many intermittent faults arise under stress: a computer that crashes only during heavy tasks may be overheating or running out of memory.
- **Check connections.** Loose cables, worn plugs, and corroded contacts cause faults that come and go. Wiggle gently and see.
- **Rule out interference** and shared resources (many devices on one network; a microwave oven near a Wi-Fi router).
- **Make it more frequent.** If you can stress the system, you can trigger the fault on demand.

## Correlation and cause during troubleshooting

When a problem appears right after you did something, it is natural to blame that action. Often correctly, sometimes not. Two things happening close together may be a coincidence, or both may result from a third cause. Test the link: undo the change and see whether the problem goes away, then redo it and see whether it returns. If you can switch the problem on and off by changing one thing, that is strong evidence of cause.

*Example 9.* Your internet slows every evening around 8 pm. Blaming your provider is plausible, but evenings are also when everyone at home streams video. Test: pause all streaming devices and run a speed test at 8 pm. If speeds are fine, the cause is your own household's use or your router's capacity, not the provider.

## Know when to stop, ask or call a professional

- **Safety first.** Do not work on mains electricity, gas appliances, or anything involving fuel or high pressure unless qualified. Switch off and isolate power before opening devices. Do not bypass safety devices.
- **Know your limits and the cost of being wrong.** Experimenting with a spreadsheet is risk-free if you have a copy. Experimenting on your only copy of important data is not. **Back up first.**
- **Time-box.** Decide in advance how long you will try (say 30 minutes), then ask for help. Often explaining the problem to someone else reveals the answer.
- **Ask well.** Describe the symptoms, what you expected, what changed, what you tried and what happened. A good question, as in Chapter 3 of *The Craft of Clear Communication*, makes a good answer likely.
- **Escalate** when the problem is beyond your skills, or when the potential damage is large.

## Fix the cause, not just the symptom

A **symptom fix** makes the problem go away for now. A **root-cause fix** removes the reason it happened. Pushing the reset button on a tripped circuit breaker fixes the symptom (no power). Finding that a faulty appliance caused the trip fixes the cause. Repeatedly topping up a leaking tyre treats the symptom.

The "five whys" technique from Chapter 3 of *The Craft of Clear Communication* is useful here. *The website crashed. Why? Out of memory. Why? A report loaded all records. Why? Nobody limited the query. Why? There was no review step. Why? Nobody owns the process.* Fixing only the first answer means it will crash again.

After the fix:

- **Verify.** Reproduce the original conditions and check that the problem is gone.
- **Check for side effects.** Did the fix break anything else?
- **Record it.** A short note ("Router dropped connection because of the old firmware; updated on 12 March") saves hours next time.
- **Prevent recurrence** if you can: a backup, a reminder, a better setting, a spare part.

## Patterns worth knowing

- **"It worked before."** Look at what changed since.
- **"It works for them but not for me."** Compare environments difference by difference.
- **"It works on my machine."** The difference between environments (versions, settings, data) is the cause.
- **"It broke after the update."** Possible cause, but check by rolling back, if safe.
- **"It's dead, nothing happens."** Power chain: socket, cable, adapter, switch, fuse, battery.
- **"It does something, but the wrong thing."** Input, settings or data are wrong; the machine is doing what it is told.
- **"It is slow."** Look for the bottleneck: what is the limiting resource (network, disk, memory, processor, a single person approving each step)? Measure where the time goes.
- **"Two things must both be true."** A fault could be in either or in their interaction. Test each separately.
- **"The second problem hides the first."** After fixing one fault, others may be revealed.

## A worked example: a slow computer

*Your laptop has become slow over the past two weeks.* 

**Define:** Programs take much longer to open, and the fan is noisy. It was fine a month ago.

**Facts:** Slow for everything, not one app. Started about two weeks ago. A large software update was installed three weeks ago. Disk is 96 percent full. A browser window has 40 tabs open.

**Hypotheses:** (a) Disk nearly full, which can slow operating systems because of lack of temporary space; (b) too many tabs and apps using memory; (c) a background process (an update or a scan) using the processor; (d) overheating from dust; (e) malware (less likely, but check).

**Ranking by ease and likelihood:** Check memory and processor use in the task manager (a minute). Close tabs (easy). Free disk space (easy and likely helpful). Check for malware with the built-in scanner (a few minutes). Clean the vents (low cost, if dusty).

**Test one at a time:** Task manager shows memory use at 95 percent, mostly the browser. Close most tabs: memory use falls to 55 percent and the laptop becomes more responsive. But it is still slow to start. Next, free 30 GB of disk by deleting old downloads: start-up time improves from 3 minutes to 1 minute 20 seconds. Fan noise remains: clean the vents, which has a dusty filter, and the fan quietens.

**Verify and record:** Normal speed returns. Note: "Slowness was due to low memory (too many tabs), a nearly full disk, and dust. Set up a reminder to check storage monthly."

Notice that three causes contributed. Fixing only one would have helped partially. A systematic approach keeps going until the problem is fully resolved, while testing each change on its own.

## Troubleshooting in organisations and processes

The same method applies to a process that fails: a late delivery, a recurring error in a report, a team that misses deadlines. Define the problem with data (how often, where, since when), compare good cases with bad ones, look for what changed, test one change at a time, and look for the root cause. The warning is to avoid blaming people first. Most process failures arise from unclear steps, missing information or poor tools, which better design fixes. Asking "what made it easy to make this mistake?" is more useful than "who made the mistake?"

## Common mistakes

- **Changing several things at once.**
- **Not writing down what you tried.**
- **Skipping the simple checks.**
- **Assuming the first idea is right** and ignoring contrary evidence.
- **Not reading the error message.**
- **Fixing symptoms only.**
- **Working without a backup** when data are at risk.
- **Not undoing a change that did not help,** which leaves a mess of new variables.
- **Giving up the method when frustrated.** If you are going in circles, stop, restate the problem, and list what you know for sure and what you have assumed.

## A short problem set

1. A kettle does not heat. Give a sequence of checks, from simplest to more involved.
2. A shared document shows a total that is 12 less than expected. What would you check?
3. A tap drips. Your first thought is a worn washer. How would you test the hypothesis safely?
4. A group of 64 files is processed by a script and the 37th is suspected of crashing it. If you did not know which, what is the maximum number of test runs needed to find the failing file by halving?
5. A web page loads slowly only on your phone's mobile connection. What does this tell you, and what would you test next?

### Answers

1. Check the kettle is on its base and the base is plugged in; check the socket by plugging in another device; check the switch and any indicator light; check the fuse in the plug (if applicable); check for a tripped breaker; check for limescale blocking sensors or a safety cut-out that needs resetting. If none helps, the element or thermostat may have failed, and replacing the kettle is often cheaper than repairing it. Do not open mains devices unless qualified.
2. Look for numbers stored as text, hidden rows or filtered rows, a row outside the sum range, a typed value of 12, a changed formula or a manual override, and compare with the previous version of the document.
3. Turn off the water supply to the tap (isolation valve or the main stop tap), open the tap to release the pressure, then dismantle it and inspect the washer. Replace it if worn, and reassemble and test. If the drip is from a different part (the spindle seal), the symptom will persist, which tells you the washer was not the cause.
4. Binary search: 2 to the 6th is 64, so at most 6 test runs: for example, run files 1 to 32; if it crashes, the culprit is in that half. Repeat on the half until a single file remains.
5. The problem is specific to the mobile connection, so the page and the server are probably fine, since other connections load it quickly. Test: try the same phone on Wi-Fi, test other pages on the mobile connection, check signal strength and data limits (some plans throttle after a quota), and try another device on the same mobile network.

## Key ideas

- Define the problem precisely, and ask what changed.
- Check simple things first, and rank hypotheses by likelihood and ease of testing.
- Change one thing at a time, predict the result, and undo changes that did not help.
- Use a known-good comparison, and halve the search space with binary search.
- Look at what is really happening: error messages, logs and measurements.
- Make intermittent problems visible with logs and patterns.
- Fix the root cause, verify, and record what you learned. Stay safe and back up before experiments.

## Practice

1. Next time something breaks, write down the problem statement, three hypotheses, and the order in which you will test them, before touching anything.
2. Make a short troubleshooting checklist for a device you own (router, car, bike).
3. Think of a recurring problem at work and ask the five whys until you reach something you can change.
